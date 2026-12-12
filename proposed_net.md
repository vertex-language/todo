# Proposed: networking in Vertex — what's next

Trimmed 2026-12-10 to open work only. Built and no longer listed: std's
addresses, lookup, TCP, UDP, the reactor, `io` streams, `bytes`, secure
`random` (`getentropy`), `signal.on`/`signal.ctrlC`, the test clock
(`time.pause`/`time.advance`), `task.timeout`, `TcpListener.bindReusePort`;
the `http` package (HTTP/1.1 client and server); and the `crypto` primitives
TLS needs (SHA-2/3, HMAC, HKDF, AES-GCM, ChaCha20-Poly1305, X25519, ECDSA,
Ed25519, RSA, ML-KEM, `X25519MLKEM768`, PEM/DER keys).

**The line is the socket API.** If the kernel implements a protocol, std
wraps it. If user space implements it (TLS, HTTP/2, QUIC, DNS messages,
WebSocket, URLs, proxies), it's a package.

---

## 1. Packages to build, in order

| Package | Contents | Depends on |
| --- | --- | --- |
| `tls` | TLS 1.3 and 1.2, X.509 chain validation, SNI, ALPN, the OS trust store (Security.framework on macOS), `tls.Listener` wrapping any `net.Listener`, `tls.Stream` implementing `io.Reader + io.Writer`. Sans-I/O core; `X25519MLKEM768` key exchange on by default. A QUIC mode that hands out handshake messages and keys. ECH and kernel TLS later | `crypto` |
| `http`, next | HTTPS in the client and server (the client errors with "requires TLS" today), HTTP/2 chosen by ALPN, proxies from the environment (`CONNECT`, SOCKS5), `Content-Encoding` once `compress` exists | `tls` |
| `websocket` | RFC 6455 framing, client and server upgrade from `http`, `wss://` over `tls`, RFC 8441 over HTTP/2 later. Its own package until the API settles | `http`, `tls` |
| `url` | WHATWG `Url`: parse, build, join, percent-encoding. `http/url.vs` is HTTP-only; move it out once `websocket` or `dns` needs it | — |
| `dns` | DNS messages; SRV, TXT, MX, HTTPS and SVCB records; DNS over HTTPS and TLS; a caching resolver | `http`, `tls` |
| `quic` | RFC 9000–9002, streams, datagrams (RFC 9221), migration. Sans-I/O core with a driver over `UdpSocket`. Its own repo | `tls`, std section 3 |
| `http/h3` | HTTP/3 and QPACK, a sub-package so `import "http"` doesn't pull in QUIC. Once imported, the client follows `Alt-Svc` | `http`, `quic` |

Connect racing with HTTPS DNS records (and QUIC against TCP) belongs in
`http`, not std: it needs records `getaddrinfo` can't return.

## 2. Still missing in std

| Item | Notes |
| --- | --- |
| Unmapped peer addresses | On a dual-stack socket, report an IPv4 peer as `Ipv4Address`, not `::ffff:a.b.c.d`, so `IpPrefix` allow-lists and logs work (Go does this; Rust doesn't). `decodeAddress` in `net/sys.vs` returns the mapped form; `toCanonical()` exists to call there. Add it to the usage guide's differences from Rust |
| `net.Socket` | A builder to configure before `bind`/`connect`: `Socket.tcp(Family.V6)`, `.setReuseAddress`, `.setReusePort`, `.setOnlyV6`, `.setReceiveBufferSize`, `.setSendBufferSize`, `.bindToInterface`, then `.listen(backlog)`, `.connect(to)` or `.bind(to)` + `.intoUdpSocket()`. Today the socket type is internal and only `bindReusePort` is exposed, with a fixed backlog |
| Raw handles | `fromRawFd`/`intoRawFd` (only `asRawFd` exists), and `asRawHandle` etc. once Windows exists. The escape hatch for ICMP, kernel TLS and unwrapped `SO_*` options |
| Unix sockets | `UnixStream`, `UnixListener` (implementing `net.Listener`), `UnixDatagram`; abstract names on Linux; `peerCredentials`; handle passing (`SCM_RIGHTS`). `net/listener.vs` already mentions them; none exist |
| `net.interfaces()` | `Interface { name, index, addresses: Vec<IpPrefix>, isUp, isLoopback, supportsMulticast }` from `getifaddrs`. mDNS and multicast need it |
| Zero-copy file sending | `sendfile`/`splice` inside `io.copy` from a file to a socket, with no API change. Matters for static file serving in `http` |
| Windows reactor | Readiness-based (`ProcessSocketNotifications` or AFD poll, as `mio` does), not IOCP, so the borrowed-buffer `Reader` trait stays. Needs std's Windows OS layer first. Listeners set `SO_EXCLUSIVEADDRUSE` there |
| Systemd socket activation | `net.Listener.fromInherited()` reading `LISTEN_FDS`. Could instead be a package over raw handles |

## 3. UDP for QUIC (std)

What `quinn` needed `quinn-udp` for. Two methods carry it all:
`udp.sendMessage(&Transmit)` and
`udp.recvMessages(&mut [RecvMeta], &mut [ByteBuffer])`, where `Transmit` and
`RecvMeta` hold the remote and local address, ECN bits and segment size.

| Item | Contents |
| --- | --- |
| Batching | Many datagrams per system call (`sendmmsg`/`recvmmsg`) |
| Segmentation offload | GSO and GRO (Linux `UDP_SEGMENT`/`UDP_GRO`) |
| ECN | Set and read ECN bits per datagram |
| Local address per datagram | `IP_PKTINFO`/`IPV6_RECVPKTINFO` |
| Don't fragment | `IP_DONTFRAG`/`IP_MTU_DISCOVER` |

## 4. Nearby gaps

Not networking protocols, but the first things an HTTPS or WebSocket service
reaches for, and missing from both std and the packages today:

| Item | Where | Notes |
| --- | --- | --- |
| JSON | std `encoding/json`, next to `base64` and `hex` | Go keeps it in std; nearly every HTTP API needs it. Derive-based encode and decode, plus a `Value` tree |
| Compression | a `compress` package | gzip/deflate first (for `Content-Encoding` and WebSocket `permessage-deflate`), then zstd and brotli |
| Certificates for tests | `tls/testing` | Generate a throwaway CA and leaf certificate in a test, so HTTPS tests need no files |

## 5. Order of work

1. Unmapped peer addresses (small, and changes what peers look like).
2. `tls`, then HTTPS and HTTP/2 in `http`.
3. `websocket`; `url` moves out of `http` at the same time.
4. `net.Socket`, raw handles, Unix sockets, `net.interfaces()`; JSON and
   `compress` alongside.
5. `dns`.
6. UDP for QUIC, then `quic` and `http/h3`.
7. The Windows reactor, once std's Windows OS layer exists.

## 6. Open questions

| # | Question | Recommendation |
| --- | --- | --- |
| 1 | Can `import "http"` work in a script with no `vs.mod`? | Yes, for official modules: fetch the newest compatible release on first use and record it in `vs.sum`. Needs the registry; `vs.mod` already reserves `require NAME VERSION` for it |
| 2 | Is `quic` written in Vertex, or a wrapper over `msquic`/`ngtcp2` first? | Pure Vertex, as `crypto` is. Decide for certain when it's next |
| 3 | `for await` over `incoming()` and other `AsyncIterator`s? | A language question. Until then, call `.next().await` in a loop |
| 4 | Does `tls` read the OS trust store, ship its own roots, or both? | OS store by default (Security.framework, then the system bundle on Linux), with an option for a fixed root set |
