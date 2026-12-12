# Proposed: the `tls` package

Written 2026-12-10. Nothing here is built. It covers what TLS looks like to
the people who use it, how its names line up with `http`, `crypto` and
`window`, and what it takes from TLS libraries in other languages.

TLS is item 1 in `proposed_net.md`: HTTPS, `wss://`, DNS over TLS and QUIC
all wait on it.

## The shape: config for `http`, a layer for everything else

Go splits TLS in two, and Vertex should too:

- **For HTTP, TLS is settings you hand to `http`.** In Go you write
  `http.ListenAndServeTLS(addr, certFile, keyFile, h)` or set
  `http.Server{TLSConfig: …}` and `http.Transport{TLSClientConfig: …}`.
  `net/http` wraps the connections itself. Deno (`Deno.serve({ cert, key })`),
  Bun (`Bun.serve({ tls })`) and Node (`https.createServer({ key, cert })`)
  do the same. Rust is the exception: with axum you wire `tokio-rustls` in by
  hand, and that's a common complaint, not a model.
- **`http` has to own the handshake anyway.** HTTP/2 is chosen inside the
  TLS handshake (ALPN). If a user handed `http` a listener that had already
  finished the handshake, `http` couldn't offer `h2`. Go's `ServeTLS` copies
  the config and adds `"h2"` for this reason.
- **Underneath, `crypto/tls` is a layer over a connection.** `tls.Conn` wraps
  a `net.Conn` and is one, and `tls.Dial`, `tls.Listen` and `tls.NewListener`
  exist. That's what Postgres drivers, SMTP STARTTLS, Redis clients and QUIC
  use, and what `net/http` uses inside. Few people call it for HTTP.

So in Vertex, `tls` provides two things. The **settings types**
(`ServerConfig`, `ClientConfig`, `Identity`, `RootStore`) are what `http`
takes, as `tls.Config` is in Go. The **connection layer** (`tls.Stream`,
`tls.connect`, `tls.Listener`) is for other protocols, and it's what `http`
uses inside.

---

## 1. What using it looks like

### HTTPS client: nothing to set up

HTTPS works through `http`, with the OS's trusted roots, as `http.Get` does
in Go and `fetch` does in Deno and Bun:

```vertex
let res = http.get("https://example.com/").await?
println("{} {}", res.status(), res.text()?)
```

Custom trust, or a client certificate, is a `ClientConfig` given to the
`Client`. `http` sets ALPN itself (`h2` and `http/1.1`, whichever it speaks),
so users never list protocols:

```vertex
import "http"
import { Client } from "http"
import { ClientConfig, Identity, RootStore } from "tls"

let client = Client.new().withTls(
    ClientConfig.new()
        .withRoots(RootStore.fromPemFile("internal-ca.pem")?)
        .withIdentity(Identity.fromPemFiles("client.pem", "client.key")?)
)
let res = client.get("https://api.internal:8443/status").await?
```

### HTTPS server: one call

```vertex
package main

import "http"
import { Request, Response } from "http"
import { Identity, ServerConfig } from "tls"

async func hello(req: Request) -> Response {
    Response.fromText(format("hello over TLS: {}", req.path()))
}

async func main() -> Result<(), http.Error> {
    let identity = Identity.fromPemFiles("cert.pem", "key.pem")?
    http.serveTls(":8443", ServerConfig.new(identity), hello).await
}
```

This is `http.serve` with TLS: the same thread-per-core server, with each
connection's handshake run in its own task on its core, so a slow client
never holds up others. `http.serveTlsListener(listener, config, handler)` is
the form for a listener you bound yourself, as `http.serveListener` is today.

### Several names, and certificates that change

Still a `ServerConfig` passed to `http`. Only how the config finds a
certificate changes:

```vertex
import { CertificateSet, Identity, ServerConfig } from "tls"

let certs = CertificateSet.new()
    .with("example.com", Identity.fromPemFiles("example.pem", "example.key")?)
    .with("*.example.org", Identity.fromPemFiles("org.pem", "org.key")?)
http.serveTls(":443", ServerConfig.new(certs), handler).await
```

`ServerConfig.new` takes any `CertificateResolver`. An `Identity` is the
simplest one (it always answers with itself), `CertificateSet` picks by name,
and an `acme` package that fetches certificates from Let's Encrypt would be
another, as `autocert` is in Go. So would a resolver that swaps certificates
without a restart.

### Mutual TLS, and what the handler sees

```vertex
import { ClientAuth, RootStore, ServerConfig } from "tls"

let config = ServerConfig.new(identity)
    .withClientAuth(ClientAuth.required(RootStore.fromPemFile("clients-ca.pem")?))

async func handler(req: Request) -> Response {
    // `Some` on HTTPS connections, like Go's `r.TLS`.
    match req.tls() {
        Some(info) => Response.fromText(format("hello {}", info.peerCertificates()[0].subject()))
        None => Response.badRequest("TLS required")
    }
}
```

### Tests, with no certificate files

```vertex
import "tls/testing"

@test
async func httpsRoundTrip() {
    let ca = testing.Authority.new()
    let server = ServerConfig.new(ca.issue(&["localhost"]))
    let client = Client.new().withTls(ClientConfig.new().withRoots(ca.roots()))
    // Serve with `http.serveTlsListener(listener, server, app)`, then
    // `client.get("https://localhost:PORT/")` …
}
```

### Other protocols: the connection layer

For anything that isn't HTTP, such as a database driver, SMTP, a custom
protocol or the inside of `websocket`, `tls` wraps a stream directly:

```vertex
import "tls"
import { ClientConfig, ServerConfig } from "tls"
import { TcpStream } from "net"

// Connect and handshake. The server name (SNI, and the name the certificate
// must match) is taken from the address.
var stream = tls.connect("db.example.com:5433").await?
stream.writeAll(request).await?

// Upgrade a connection that's already open (STARTTLS, Postgres SSLRequest).
let tcp = TcpStream.connect("mail.example.com:587").await?
// … plain-text greeting and STARTTLS …
let stream = ClientConfig.new().connect("mail.example.com", tcp).await?

// Serve a custom protocol over TLS. `tls.Listener` is a `net.Listener`.
let listener = tls.listen(":7443", ServerConfig.new(identity).withAlpn(&["myproto/1"])).await?
loop {
    let (stream, peer) = listener.accept().await?
    // …
}
```

`withAlpn` exists for these protocols. `http` sets its own.

### Blocking forms

As in `window` and `http`, every async call has a blocking form named
`…Blocking`, for programs with no async runtime: `http.getBlocking` and
`client.sendBlocking` work with `https://` URLs, and the connection layer
has `tls.connectBlocking`, `config.connectBlocking` and `tls.listenBlocking`.

---

## 2. Naming, and why

### Conventions `tls` follows from the packages that exist

| Convention | Where it comes from | In `tls` |
| --- | --- | --- |
| A builder from `.new()`, then `with…` calls (Vertex has no default field values) | `WindowOptions.new().withTitle(…)`, `Client.new().withTimeout(…)` | `ClientConfig.new().withRoots(…)`, `ServerConfig.new(identity).withClientAuth(…)` |
| TLS is a setting of the protocol that uses it | `http.serve` today; Go's `http.Server.TLSConfig` | `http.serveTls(addr, ServerConfig, h)`, `Client.new().withTls(ClientConfig)`, `req.tls()` |
| Package-level functions for the common case | `http.get`, `http.serve`, `http.serveListener` | `tls.connect`, `tls.listen` (for protocols other than HTTP) |
| `…Blocking` for the blocking form of every async call | `Window.openBlocking`, `http.getBlocking`, `password.hashBlocking` | `https://` in `http.getBlocking`; `tls.connectBlocking`, `config.acceptBlocking` |
| One `Error` with an `ErrorKind`, and a `Result<T>` alias | `window.Result`, `crypto.Error`, `http.Error` | `tls.Error`, `tls.ErrorKind`, `tls.Result<T>` |
| `fromPem`/`fromDer`/`toPem`/`toDer`, plus file forms | crypto's key types, `AnyPrivateKey.fromPem` | `Identity.fromPem`, `Certificate.fromDer`, `RootStore.fromPemFile` |
| Implement std's traits instead of adding new ones | `http.serveConnection` is generic over `io.Reader + io.Writer` | `tls.Stream` is `Reader + Writer`; `tls.Listener` is a `net.Listener` |
| Sans-I/O core under the async API | `parseRequestHead`, `ChunkDecoder.decode(&mut input, &mut output)` | `tls.Connection` with `receive` and `transmit` (section 4) |
| A `testing` sub-package | `window/testing` | `tls/testing` |
| A sub-package for an opt-in layer | `crypto/password`, the planned `http/h3` | `tls/quic` |
| Algorithms are types or enum cases, never strings | `Sha256`, `SignatureAlgorithm.EcdsaP256Sha256` | `Version.Tls13`, `Group.X25519MlKem768`, ALPN as protocol bytes |
| Secrets redact in `Debug` and zero on drop | `SecretBytes`, `SymmetricKey` | `Identity` and session tickets don't print or keep key bytes |

### Names chosen against other libraries

| Concept | Go | Rust (rustls, tokio-rustls) | Swift NIO / Apple | Deno, Node | **Vertex** |
| --- | --- | --- | --- | --- | --- |
| HTTPS server | `http.ListenAndServeTLS`, `Server.TLSConfig` | wired by hand (`axum-server`, `tokio-rustls`) | `NIOSSLServerHandler` in the pipeline | `Deno.serve({ cert, key })`, `https.createServer` | **`http.serveTls(addr, ServerConfig, handler)`** |
| HTTPS client settings | `Transport.TLSClientConfig` | `reqwest` `ClientBuilder.use_preconfigured_tls` | `TLSConfiguration` on the client | `Deno.createHttpClient({ caCerts })`, `https.Agent` | **`Client.new().withTls(ClientConfig)`** |
| TLS details in a handler | `r.TLS` | extension added by the acceptor | channel state | `req.socket.getPeerCertificate()` | **`req.tls()`** |
| Settings | `tls.Config` (one type for both sides) | `ClientConfig`, `ServerConfig` | `TLSConfiguration` | options object | **`ClientConfig`, `ServerConfig`** |
| Certificate chain plus private key | `tls.Certificate` (misleading: it holds a key) | `CertifiedKey` | `SecIdentity`, `NIOSSLIdentity` | `{ cert, key }` | **`Identity`** |
| One X.509 certificate | `x509.Certificate` | `CertificateDer` | `SecCertificate` | `X509Certificate` | **`Certificate`** (from `crypto/x509`) |
| Trusted roots | `x509.CertPool` | `RootCertStore` | trust roots | `caCerts`, `ca` | **`RootStore`** |
| Client handshake (other protocols) | `tls.Dial`, `tls.Client(conn, cfg)` | `TlsConnector.connect(name, io)` | `NIOSSLClientHandler` | `Deno.connectTls`, `tls.connect` | **`tls.connect(addr)`, `config.connect(name, io)`** |
| Server (other protocols) | `tls.Listen`, `tls.NewListener` | `TlsAcceptor.accept(io)` | `NIOSSLServerHandler` | `Deno.listenTls`, `tls.createServer` | **`tls.listen(addr, cfg)`, `tls.Listener.new(l, cfg)`, `config.accept(io)`** |
| An open connection | `*tls.Conn` | `TlsStream<IO>` | channel | `TlsConn`, `TLSSocket` | **`tls.Stream<S>`** |
| Choosing a certificate per connection | `GetCertificate` callback | `ResolvesServerCert` trait | `sniHandler` | `SNICallback` | **`CertificateResolver` trait** |
| The sans-I/O core | (none; `QUICConn` for QUIC only) | `ClientConnection`, `ServerConnection` | (none) | (none) | **`tls.Connection`** |

Reasons behind the choices:

- **HTTPS is `http.serveTls` and `Client.withTls`, not a listener the user
  builds,** for the reasons at the top.
- **Separate `ClientConfig` and `ServerConfig`**, as in rustls. Go's single
  `tls.Config` has about forty fields and half of them mean nothing on one
  side. Two types mean the compiler rejects `withClientAuth` on a client.
- **`Config`, not `Options`.** `WindowOptions` is passed once to `Window.open`.
  A TLS config is built once, shared through an `Arc` by every connection, and
  holds caches (session tickets, the parsed root store). Rust, Swift and Go
  all call that a configuration. The rule for the ecosystem would be:
  `…Options` for arguments to one call, `…Config` for long-lived shared
  settings.
- **`Identity`** instead of Go's `Certificate`, a name that confuses everyone
  because the type holds a private key. "Identity" is the word Apple, Java
  key stores and `native-tls` use for a certificate chain plus its key.
- **`connect` and `accept`** match `TcpStream.connect` and
  `Listener.accept` in std. Go's `Dial` isn't a std word in Vertex.
- **`Stream<S>`** is generic over the transport, so the same type wraps a
  `TcpStream`, a Unix socket, an `io.duplex` in tests, or a proxy tunnel.

### Patterns newer libraries have converged on

1. **TLS is a setting of the protocol, not something the user assembles.**
   Go's `http.Server.TLSConfig`, `Deno.serve({ cert, key })`,
   `Bun.serve({ tls })`: the protocol owns the handshake.
2. **Safe defaults with no algorithm knobs.** Go and rustls both stopped
   letting people configure TLS 1.3 cipher suites. You choose a minimum
   version and nothing else. `tls` has no cipher-suite setting at all.
3. **Post-quantum key exchange on by default.** Go 1.24, rustls with
   aws-lc-rs, Chrome and Cloudflare offer `X25519MLKEM768` first.
   `crypto` already has the hybrid KEM, so `tls` offers it first from day one.
4. **Trust what the OS trusts.** Go on macOS and `rustls-platform-verifier`
   ask the OS to verify the chain instead of shipping their own root bundle,
   which picks up enterprise roots and the OS's revocation and distrust
   decisions. Zig reads the OS bundle.
5. **A sans-I/O core with thin async and blocking layers.** rustls is built
   this way, and Go added `QUICConn` for the same reason. It also gives QUIC what it needs, since QUIC
   carries TLS handshake messages in its own frames.
6. **Certificates come from a resolver, not a file read at startup.** Caddy,
   Go's `autocert` and rustls' `ResolvesServerCert` make ACME and hot reload
   a resolver plugged into the server config.
7. **An immutable config shared by every connection**, as with rustls'
   `Arc<ServerConfig>`. It's cheap to clone, and it's where session caches
   live.
8. **SNI and ALPN are handled for you**, from the address and by the
   protocol. ECH (Encrypted ClientHello), which hides the server name, is
   shipping in browsers and rustls has a client side. Phase 3 here.
9. **Kernel TLS offload** after the handshake, which Linux supports and Rust
   reaches through the `ktls` crate. Phase 3 here.

---

## 3. API outline

### In `http`

```vertex
public async func serveTls<A: ToSocketAddresses, H: Handler>(addr: A, config: tls.ServerConfig, handler: H) -> Result<()>
public async func serveTlsListener<L: net.Listener, H: Handler>(listener: L, config: tls.ServerConfig, handler: H) -> Result<()>
// serveWithShutdown and serveWorkStealing get TLS forms the same way (see open question 8).

Client.withTls(config: tls.ClientConfig) -> Client     // the default is ClientConfig.new()
Request.tls() -> Option<&tls.ConnectionInfo>           // set on HTTPS server connections
ErrorKind.Tls                                          // `err.tlsError()` gives the `tls.Error`
```

`http` replaces any ALPN list in the config with the protocols it speaks, so
adding HTTP/2 later changes nothing for users.

### In `tls`

```vertex
// The connection layer, for protocols other than HTTP.
// `addr` is parsed as std's `net.HostPort` ("example.com:443", "[::1]:443"),
// which keeps the host name for SNI; a `ToSocketAddresses` would lose it.
public async func connect(addr: &string) -> Result<Stream<TcpStream>>
public async func connectWith(addr: &string, config: ClientConfig) -> Result<Stream<TcpStream>>
public async func listen<A: ToSocketAddresses>(addr: A, config: ServerConfig) -> Result<Listener<TcpListener>>
// … and each `…Blocking`.

// Both configs are immutable once built and cheap to clone (an `Arc` inside),
// so they're passed by value and shared by every connection.
public struct ClientConfig
    new() -> ClientConfig       // OS trust, TLS 1.3 (1.2 from phase 2), X25519MLKEM768 first
    withRoots(RootStore), withAlpn(&[&string]), withMinVersion(Version)
    withIdentity(Identity)      // client certificate, for mutual TLS
    withResumption(bool)        // on by default
    withEarlyData(bool)         // 0-RTT, off by default (phase 2)
    withVerifier(Arc<dyn ServerVerifier>)   // replaces chain checking entirely
    connect<S: Reader + Writer>(serverName: &string, io: S) -> Result<Stream<S>>  (async and Blocking)

public struct ServerConfig
    new<R: CertificateResolver>(certificates: R) -> ServerConfig   // an Identity, a CertificateSet, …
    withAlpn(&[&string]), withMinVersion(Version), withClientAuth(ClientAuth)
    withHandshakeTimeout(Duration)          // 10 s by default; `http` and `Listener` apply it
    withTicketLifetime(Duration)
    accept<S: Reader + Writer>(io: S) -> Result<Stream<S>>                         (async and Blocking)

public struct Stream<S>         // Reader + Writer when S is; BlockingReader + BlockingWriter when S is
    info() -> &ConnectionInfo
    getRef() -> &S, intoInner() -> S
    close() (from `Writer`) sends close_notify; split() as `TcpStream.split`

public struct Listener<L: net.Listener>     // implements net.Listener with Stream = tls.Stream<L.Stream>
    new(inner: L, config: ServerConfig) -> Listener<L>

public struct ConnectionInfo    // what `Stream.info()` and `http`'s `req.tls()` return
    version() -> Version, alpn() -> Option<&string>, serverName() -> Option<&string>
    peerCertificates() -> &[Certificate], wasResumed() -> bool

public struct Identity          // a certificate chain and a `Box<dyn crypto.Signer>`; a CertificateResolver
    new(chain: Vec<Certificate>, key: Box<dyn Signer>) -> Result<Identity>   // checks key matches leaf
    fromPem(certs: &string, key: &string), fromPemFiles(certPath, keyPath)

public struct RootStore
    system() -> RootStore, empty(), fromPem(&string), fromPemFile(path), with(Certificate)

public trait CertificateResolver: Send + Sync {
    func resolve(&self, hello: &ClientHello) -> Option<Arc<Identity>>
}
public struct ClientHello       // serverName(), alpn(), signatureAlgorithms()
public struct CertificateSet    // a CertificateResolver: exact names and `*.` wildcards

public trait ServerVerifier: Send + Sync {
    func verify(&self, chain: &[Certificate], serverName: &string, now: SystemTime) -> Result<()>
}
public enum ClientAuth          // none(), optional(RootStore), required(RootStore)

public enum Version { Tls12, Tls13 }
public enum Group { X25519MlKem768, X25519, P256, P384 }   // reported, not configured in phase 1

public enum ErrorKind {
    Io                  // the transport failed
    TimedOut            // handshake timeout
    BadCertificate      // see `certificateError()`: UnknownIssuer, Expired, NotYetValid, NameMismatch, Revoked, BadSignature, UnsupportedAlgorithm
    HandshakeFailed     // no shared version, group, cipher or ALPN protocol
    AlertReceived       // the peer sent a fatal alert; `alert()` says which
    Decode              // malformed record or message
    Unsupported
    ClosedWithoutNotify // the peer closed the transport without close_notify (a possible truncation)
}
```

**Errors through `io`:** `Stream`'s `read` and `write` return `io.Result`,
because that's the `Reader` trait. A TLS failure while reading becomes an
`io.Error` of kind `InvalidData` that carries the `tls.Error` as its source.
`tls.Error.fromIo(&err)` gets it back. `http` reports a bad certificate as
`http.ErrorKind.Tls` with the `tls.Error` inside.

**Handshakes in `tls.Listener.accept`:** a slow or malicious client mustn't stall
the accept loop. `Listener` accepts TCP connections, runs their handshakes
concurrently (each limited by `withHandshakeTimeout`), and returns them from
`accept` as they finish. Failed handshakes are dropped and counted in
`listener.failedHandshakes()`. They never become an `accept` error, so a
server loop doesn't die because one client sent garbage.

---

## 4. The sans-I/O core

```vertex
import { Connection } from "tls"
import { ByteBuffer } from "bytes"

var conn = Connection.client(config, "example.com")?   // or Connection.server(config)
var toPeer = ByteBuffer.new()
var fromPeer = ByteBuffer.new()

// Until `conn.isHandshaking()` is false: send what `transmit` produces,
// and feed what arrives to `receive`.
conn.transmit(&mut toPeer)?                 // first, the ClientHello
conn.receive(&mut fromPeer)?                // consumes whole records, leaves the rest

conn.writePlaintext(b"hello")?               // encrypted by the next transmit
let n = conn.readPlaintext(&mut buf)?        // what has been decrypted so far
```

`Stream`, `Listener`, the blocking forms and `tls/quic` are all thin layers
over `Connection`. Interop and fuzz tests drive it directly, with no sockets.

`tls/quic` exposes the handshake without records, as RFC 9001 asks.
`QuicConnection` takes and gives handshake bytes per encryption level
(`Initial`, `Handshake`, `OneRtt`), and hands out packet-protection `Keys` as
they're derived. This is the same split as Go's `QUICConn` and
`rustls::quic`.

---

## 5. What `tls` does and doesn't do

**Defaults**

- TLS 1.3. Once TLS 1.2 lands (phase 2), both sides accept it too unless a
  config sets `withMinVersion(Version.Tls13)`.
- Key exchange: `X25519MLKEM768`, then `X25519`, `P256`, `P384`.
- TLS 1.3 cipher suites: AES-128-GCM, AES-256-GCM and ChaCha20-Poly1305. ChaCha20 is
  preferred when the CPU has no AES instructions.
- TLS 1.2 is limited to ECDHE with AEAD ciphers, and requires the extended master secret
  (RFC 7627).
- Signatures: everything in `crypto.SignatureAlgorithm`. RSA-PKCS#1 is accepted only
  in certificates, never for TLS 1.3 handshake signatures.
- Session resumption with tickets. The server rotates its ticket keys.
- Records use the full 16 KiB limit, without padding.

**Never**

SSL 3, TLS 1.0 and 1.1; RSA key exchange; CBC, RC4 and 3DES; SHA-1 or MD5
signatures; renegotiation; compression; export ciphers; anything a config
could turn back on. The TLS 1.3 downgrade sentinel is always checked.

**Trust and certificates**

- Chain building, path validation, name matching (DNS and IP SANs; no
  Common Name fallback) and validity periods are in `crypto/x509`.
- On macOS the OS verifies the chain through Security.framework
  (`SecTrustEvaluateWithError`), as Go does. `tls` links the framework
  directly, and doesn't need `objc`.
- On Linux the OS bundle is read: `SSL_CERT_FILE` and `SSL_CERT_DIR` first,
  then the usual distribution paths. `crypto/x509` checks the chain.
- Windows (CryptoAPI) comes with std's Windows support.
- Revocation is left to the OS verifier where there is one. OCSP stapling
  is phase 2, and there is no CRL fetching.

**Debugging**

`SSLKEYLOGFILE` writes session keys for Wireshark only when a config sets
`withKeyLog(KeyLog.fromEnv())`. The variable alone does nothing, so it can't
be turned on by accident in production.

---

## 6. What it needs first

| Need | Where | State |
| --- | --- | --- |
| `crypto/x509`: parse certificates, build and verify chains, match names, read PEM bundles, issue certificates (for `tls/testing` and ACME) | a new `crypto` sub-package, as Go has `crypto/x509` | Missing. JWT `x5c`, S/MIME and code signing need it too, so it doesn't belong inside `tls` |
| `AnyPublicKey.fromSpkiDer(der) -> Box<dyn Verifier>` | `crypto` | Missing. Each key type parses SPKI, but nothing picks the type from the DER |
| Hashing, HKDF, AEADs, X25519, ECDSA, Ed25519, RSA-PSS, ML-KEM, `X25519MlKem768`, `Signer`, `SignatureAlgorithm.tlsCode` | `crypto` | Built |
| `io.Reader`/`Writer`, `net.Listener`, `TcpStream`, `task.timeout`, `random` | std | Built |

`http` gains `require tls git https://github.com/vertex-language/tls`, so
every `http` user fetches `tls` and `crypto`, much as Go's `net/http` always
links `crypto/tls`.

The repo would be `github.com/vertex-language/tls`, laid out like the others:

```
tls/
├── vs.mod            module tls / require crypto git https://github.com/vertex-language/crypto
├── tls.vs            the settings types, and Stream, Listener, connect, listen
├── config.vs, connection.vs, handshake/, record/, …
├── quic/             package quic: the RFC 9001 interface
├── testing/          package testing: Authority
├── examples/         client, echo-server, starttls (the connection layer)
└── tests/
```

The HTTPS examples (`https-server`, `https-client`, `mutual-tls`) go in
`http`'s `examples/`, since `tls` can't depend on `http`.

---

## 7. Phases

**Phase 1: HTTPS works.**
- `crypto/x509` and `AnyPublicKey`.
- TLS 1.3, client and server, on the sans-I/O core.
- In `http`: `https://` in the client (async and blocking), `Client.withTls`,
  `serveTls`, `serveTlsListener`, `req.tls()`.
- The settings types: `ServerConfig`, `ClientConfig`, `Identity`, `RootStore`,
  `CertificateSet`.
- OS trust on macOS and Linux.
- SNI, resumption, `X25519MLKEM768`, mutual TLS.
- `tls/testing`.
- The connection layer for other protocols: `Stream`, `Listener`, `connect`,
  `listen` and their blocking forms. `http` is built on it, so it costs little
  extra.

**Phase 2: production servers.**
- TLS 1.2, mostly so clients can reach older servers.
- `CertificateResolver` reload helpers, and an `acme` package (Let's Encrypt with TLS-ALPN-01 and HTTP-01).
- OCSP stapling, 0-RTT behind `withEarlyData`, the key log.
- `tls/quic`.
- HTTP/2 in `http` over ALPN.

**Phase 3**
- ECH, client side first.
- Kernel TLS offload on Linux (`stream.offloadToKernel()`), so `sendfile` works under TLS.
- ML-DSA certificates once CAs issue them.
- The Windows trust store.

**Testing throughout**
- RFC 8448's example handshakes as test vectors.
- BoringSSL's BoGo suite through a shim, which is how Go and rustls are tested.
- Interop runs against OpenSSL, Go and rustls in both directions.
- Fuzzing `Connection.receive`.

---

## 8. Open questions

| # | Question | Recommendation |
| --- | --- | --- |
| 1 | `ClientConfig`/`ServerConfig`, or `ClientOptions`/`ServerOptions` to match `WindowOptions`? | `Config`, and adopt the rule from section 2 for the whole ecosystem: `Options` for one call's arguments, `Config` for shared long-lived settings |
| 2 | Does X.509 live in `crypto/x509` or `tls/x509`? | `crypto/x509`: other formats need it, and it keeps `tls` depending on `crypto` only |
| 3 | Is TLS 1.2 in phase 1? | No. Ship 1.3 first and add 1.2 in phase 2. Servers that only speak 1.2 are still reachable with curl in the meantime |
| 4 | Should macOS use the OS verifier or `crypto/x509` everywhere? | The OS verifier on macOS (enterprise roots, distrust lists), with `crypto/x509` as the verifier everywhere else and for `withRoots` |
| 5 | Should `tls.connect` take `"host:port"` and infer the server name? | Yes, as `TcpStream.connect` takes an address. `config.connect(name, io)` covers the cases where the name differs |
| 6 | Should `Stream.close()` wait for the peer's `close_notify`? | Send ours and return. Reading after that reports `ClosedWithoutNotify` only if the peer didn't send one |
| 7 | Does `http` re-export `tls` types (`http.Identity`), or do users import `tls`? | Import `tls`, as Go code imports `crypto/tls` to fill in `http.Server.TLSConfig`. Re-exports hide where a type lives |
| 8 | `http` already has `serve`, `serveListener`, `serveWithShutdown` and `serveWorkStealing`. Adding a `…Tls` form of each doubles the list | Add `serveTls` and `serveTlsListener` now. If more options come (shutdown, TLS, work stealing, timeouts), move to an `http.Server.new(handler).withTls(…).withShutdown(…)` builder, as Go's `http.Server` struct is |
