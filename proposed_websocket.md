# Proposed: the `websocket` package

Written 2026-12-13. Phase 1 is now built and on `main`: the
`websocket` repo (7f8215c) and `http` (4f3f416). See "Status" below for what
differs from this proposal. This covers what
WebSockets look like to the people who use them, how the names line up with
`http`, `tls`, `url`, `window` and std, which names other languages have
converged on, and what `http` has to change first.

`websocket` is item 3 in `proposed_net.md`'s order of work. `tls` and HTTPS
are done, so it's next. `url` moves out of `http` at the same time.

## Status (2026-12-13)

Phase 1 is built and passes its tests: `http` 9, `websocket` 15. It interops
both ways with independent implementations: Node 26's built-in `WebSocket`
against the Vertex server, and the Vertex client against a hand-written Node
RFC 6455 server. The hand-written server checks fragmented UTF-8, pings,
masking and the close handshake.

Different from this proposal:

- `ws.ping(payload)` sends a ping and returns `Result<()>`. It doesn't wait
  for the pong or measure the round trip yet: with no background task, the
  pong arrives in whichever `recv` is running.
- `WebSocket` and `Receiver` don't implement `AsyncIterator` yet. Writing
  `pollNext` over the async lock needs a boxed `dyn Future`. The compiler
  can't yet coerce `Pin<Box<Fut>>` to `Pin<Box<dyn Future>>`, and std has no
  `dyn Future` users. `recv()` is the API until then.
- `Request.remoteAddress()` and `Upgraded.remoteAddress()` aren't built.
  `serveConnection` takes any stream, so the address has to be passed in.
- `closeInfo()` returns `Option<CloseInfo>`, a copy, because all three
  handles share it.
- `testing.connect(app, path)` takes the handler by value, as `http.serve`
  does.
- Also built: `ServerConfig.wrap` and `ClientConfig.wrap` (a `WebSocket`
  over a stream whose handshake is done), `ClientConfig.withCloseTimeout`,
  `ws.role()`, `ErrorKind.InvalidUrl`, and `Debug` on all three handles.
- The peer's close frame is echoed with its code and its reason, which Node
  checks.
- `http`'s client side now parses and resolves URLs with the `url` package.
  `Request.get` and the others take any `url.IntoUrl`. A URL with a username
  or password is refused. The server's per-request target parser stays in
  `http`, with no allocation.
- `http`'s upgrade hook runs in the connection's task: `serveConnection`
  awaits it rather than spawning it. Sessions stay on their core either way.

The compiler gaps worked around along the way: calling a
`Box<dyn FnOnce>`; coercing `Pin<Box<Fut>>` to `Pin<Box<dyn Future>>`;
and `task.spawn(genericAsyncFn(x))` failing the `Send` check, where
`task.spawn(async { genericAsyncFn(x).await })` works.

## The shape: a route in your `http` server, a message channel after that

Every modern stack has landed in the same place:

- **On the server, a WebSocket is a response to an HTTP request.** It isn't a
  second server on another port. Deno returns `{ socket, response }` from
  `Deno.upgradeWebSocket(req)`. Bun calls `server.upgrade(req)` inside
  `fetch`. axum's `WebSocketUpgrade` turns into a `Response` with
  `.on_upgrade(callback)`. Go's `coder/websocket` calls
  `websocket.Accept(w, r, opts)` inside an ordinary handler. Routing, auth,
  cookies and TLS all stay with `http`.
- **After the handshake, it's messages, not frames or bytes.** You send and
  receive whole text or binary messages. Ping, pong, fragmentation, masking
  and the close handshake are handled for you. `coder/websocket`, Swift's
  `URLSessionWebSocketTask`, Hummingbird and Python's `websockets` work this
  way. tungstenite's `Message` still has `Ping`, `Pong` and `Frame` variants,
  and every handler then needs a `_ => {}` arm for them, which people
  complain about.
- **You pull messages; nothing calls you back.** The browser's `onmessage`,
  Node's `ws.on('message')` and Java's `WebSocket.Listener` are the older
  callback model. Newer APIs await the next message in a loop: axum
  `socket.recv().await`, Python `async for msg in ws`, Hummingbird
  `for try await msg in inbound`, Ktor `for (frame in incoming)`, .NET
  `ReceiveAsync`. The browser is moving the same way with `WebSocketStream`,
  so that writes can wait when the peer is slow (backpressure). Vertex's
  `window` already works like this (`while let Some(event) = win.next().await`).

So in Vertex, `websocket` provides:

- `websocket.upgrade(&req, session) -> http.Response`, used from any `http`
  handler.
- `websocket.connect(url)` for clients.
- One `WebSocket` type with `send` and `recv`, for both sides.
- A sans-I/O core under all of it, as `http` and `tls` have.

---

## 1. What using it looks like

### Echo server: one route

```vertex
package main

import "http"
import "websocket"
import { Request, Response } from "http"
import { WebSocket } from "websocket"

async func echo(var ws: WebSocket) -> websocket.Result<()> {
    while let Some(msg) = ws.recv().await? {
        ws.send(msg).await?
    }
    Ok(())   // the client closed cleanly
}

async func app(req: Request) -> Response {
    match req.path() {
        "/ws" => websocket.upgrade(&req, echo)
        _ => Response.notFound()
    }
}

async func main() -> Result<(), http.Error> {
    http.serve(":8080", app).await
}
```

`upgrade` always returns a `Response`, so a handler never has an error to
deal with:

- For a valid upgrade request it's `101 Switching Protocols`. `http` writes
  it, hands the connection over, and runs `echo` as a task on the same core.
- For a plain GET it's `426 Upgrade Required`.
- For a bad handshake or a forbidden `Origin` it's `400` or `403`.

When `echo` returns, the connection is closed with code 1000. If it returns
an error, the code is 1011.

`recv` returns `Ok(None)` once the peer closes cleanly, so `while let ... ?`
is the whole read loop. Pings are answered inside `recv`. A connection that
drops without a close frame is an error (`ErrorKind.ClosedAbnormally`), not
`None`, the same split as `tls`'s `ClosedWithoutNotify`.

### Using the request: auth, path, protocols

`upgrade` borrows the request, so the handler reads what it needs first and
moves it into the session:

```vertex
async func app(req: Request) -> Response {
    let Some(user) = auth.userFrom(&req) else {
        return Response.new(StatusCode.UNAUTHORIZED)
    }
    let room = req.url().queryParam("room").unwrapOr("lobby").toString()

    ServerConfig.new()
        .withProtocols(&["chat.v2", "chat.v1"])     // server's order wins
        .withMaxMessageBytes(64 * 1024)
        .upgrade(&req, async func(ws: WebSocket) -> websocket.Result<()> {
            session(ws, user, room).await
        })
}
```

`req.url().queryParam` assumes `http` has moved to `url.Url` (section 3).
`websocket.upgrade(&req, f)` is short for `ServerConfig.new().upgrade(&req, f)`.
A real server builds its `ServerConfig` once and shares it, as with `tls`.
`ws.protocol()` says which subprotocol was agreed, if any.

### Client

```vertex
import "websocket"
import { CloseCode, Message } from "websocket"

var ws = websocket.connect("wss://echo.example.com/ws").await?
ws.sendText("hello").await?
match ws.recv().await? {
    Some(Message.Text(text)) => println("got {text}")
    Some(Message.Binary(bytes)) => println("{} bytes", bytes.len())
    None => println("server closed: {:?}", ws.closeInfo())
}
ws.close(CloseCode.NORMAL, "done").await?   // Ok if the server already closed
```

`connect` takes anything that implements `url.IntoUrl`. It accepts `ws://` and
`wss://`, and maps `http://` and `https://` to them, as the WHATWG WebSocket
standard now does. `wss://` uses the OS's trusted roots, like `http.get`.
Settings go through `connectWith`, the same shape as `tls.connect` and
`tls.connectWith`:

```vertex
import "websocket"
import { ClientConfig } from "websocket"
import tls from "tls"

let config = ClientConfig.new()
    .withProtocols(&["graphql-transport-ws"])
    .withHeader("authorization", format("Bearer {token}"))
    .withTls(tls.ClientConfig.new().withRoots(internalRoots))
    .withTimeout(Duration.fromSecs(10))           // TCP + TLS + HTTP handshake
var ws = websocket.connectWith("wss://api.internal/graphql", config).await?
```

When the server answers with anything other than `101`, the error is
`ErrorKind.Rejected`, and `err.response()` returns the `http.Response`. You
can then tell a 401 from a 404, which the browser's API never lets you see.

### Reading and writing at the same time: `intoSplit`

A chat server reads from each client while other tasks write to it. That
takes two halves, named like std's channels, and split the same way as
`TcpStream.intoSplit`:

```vertex
// `Room` is the app's own type here: a list of `Sender`s. Phase 2's
// `Broadcast` (section 6) would replace it.
async func chat(ws: WebSocket, room: Arc<Room>) -> websocket.Result<()> {
    var (sender, receiver) = ws.intoSplit()
    let member = room.join(sender.clone())     // `Sender` is `Clone`
    while let Some(msg) = receiver.recv().await? {
        room.broadcast(msg).await
    }
    member.leave()
    Ok(())
}
```

`Sender` is `Clone + Send`. Many tasks can send through it, and each message
goes out whole, never interleaved, as with `coder/websocket`'s concurrent
`Write`. The `Receiver` still answers pings: the pong goes through the shared
writer.

### Blocking client

As in `http`, `tls` and `window`, every async call on the client side has a
`…Blocking` form: `websocket.connectBlocking`, `ws.sendBlocking`,
`ws.recvBlocking`, `ws.closeBlocking`. Servers are async only, because
`http.serve` is.

### Tests, with no sockets

```vertex
import "websocket/testing"

@test
async func echoesText() {
    // Runs `app` (any http handler) over an `io.duplex`, upgrades, and
    // returns the client end.
    var ws = testing.connect(app, "/ws").await.unwrap()
    ws.sendText("hi").await.unwrap()
    assertEq(ws.recv().await.unwrap(), Some(Message.text("hi")))
}

@test
async func sessionAlone() {
    let (client, server) = testing.pair()     // two connected WebSockets
    task.spawn(echo(server))
    // ...
}
```

---

## 2. Naming: what other languages and packages converged on

### Across the popular libraries

| Concept | Browser / WHATWG | Node (`ws`), Deno, Bun | Go (`coder/websocket`, gorilla) | Rust (tungstenite, axum, fastwebsockets) | Python (`websockets`, Starlette) | Swift (Foundation, Hummingbird) | Kotlin (Ktor) | .NET | **Vertex** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Package name | — | `ws`; runtime built-in | `websocket` | `tungstenite`, `axum::extract::ws` | `websockets` | Foundation, `HummingbirdWebSocket` | `io.ktor.websocket` | `System.Net.WebSockets` | **`websocket`** |
| Connection type | `WebSocket`, `WebSocketStream` | `WebSocket` | `*websocket.Conn` | `WebSocketStream<S>`, `WebSocket` | `ClientConnection`, `WebSocket` | `URLSessionWebSocketTask`, `WebSocket` | `WebSocketSession` | `WebSocket`, `ClientWebSocket` | **`WebSocket`** |
| Server upgrade | — | `wss.handleUpgrade`, `Deno.upgradeWebSocket(req)`, `server.upgrade(req)` | `websocket.Accept(w, r, opts)`, `Upgrader.Upgrade` | `WebSocketUpgrade.on_upgrade(f)`, `upgrade::upgrade(req)` | `websocket.accept()`, `serve(handler)` | `router.ws(path) { … }` | `webSocket(path) { … }` | `AcceptWebSocketAsync()` | **`websocket.upgrade(&req, f) -> Response`** |
| Client connect | `new WebSocket(url, protocols)` | `new WebSocket(url)` | `websocket.Dial(ctx, url, opts)` | `connect_async(url)` | `connect(uri)` | `session.webSocketTask(with: url)` | `client.webSocket(url)` | `ConnectAsync(uri)` | **`websocket.connect(url)`, `connectWith(url, config)`** |
| Receive | `onmessage`, `readable` | `on('message')`, `onmessage` | `c.Read(ctx)` | `recv()`, `next()` | `recv()`, `async for` | `receive()`, `for try await` | `incoming.receive()`, `for (f in incoming)` | `ReceiveAsync` | **`recv()`, and `next()` from `AsyncIterator`** |
| Send | `send(data)`, `writable` | `send(data)` | `c.Write(ctx, typ, p)` | `send(msg)` | `send(msg)` | `send(.string/.data)`, `outbound.write` | `send(Frame.Text)` | `SendAsync` | **`send(msg)`, `sendText`, `sendBinary`** |
| Message | `string`/`Blob`/`ArrayBuffer` | `data, isBinary` | `MessageText`, `MessageBinary` + `[]byte` | `Message::Text(Utf8Bytes)`, `Binary(Bytes)` (+ control) | `str` / `bytes` | `.string`, `.data` | `Frame.Text`, `Frame.Binary` (+ control) | `WebSocketMessageType.Text/Binary` | **`Message.Text(Text)`, `Message.Binary(Bytes)`** |
| Close codes | numbers | numbers | `StatusNormalClosure`, … | `CloseCode::Normal`, … | numbers | `.normalClosure`, … | `CloseReason.Codes.NORMAL` | `WebSocketCloseStatus.NormalClosure` | **`CloseCode.NORMAL`** (consts, like `StatusCode.OK`) |
| Close | `close(code, reason)` | `close(code, reason)` | `c.Close(code, reason)` | `close(Some(frame))` | `close(code, reason)` | `cancel(with:reason:)` | `close(CloseReason)` | `CloseAsync(status, desc)` | **`close(code, reason)`** |
| Why it closed | `CloseEvent { code, reason, wasClean }` | `close` event | `CloseError` | `Message::Close(frame)` | `ConnectionClosed` | `closeCode`, `closeReason` | `closeReason` | `CloseStatus` | **`closeInfo() -> Option<&CloseInfo>`** |
| Subprotocols | `protocols` arg, `ws.protocol` | `protocols`, `ws.protocol` | `Subprotocols`, `c.Subprotocol()` | `.protocols([…])` | `subprotocols=` | `protocols:` | `protocol` | `SubProtocol` | **`withProtocols(&[…])`, `ws.protocol()`** |
| Size limit | — | `maxPayload` (100 MiB), `maxPayloadLength` (16 MiB) | `SetReadLimit` (32 KiB) | `max_message_size` (64 MiB) | `max_size` (1 MiB) | `maximumMessageSize` (1 MiB) | `maxFrameSize` | `ReceiveAsync` buffer | **`withMaxMessageBytes`, 16 MiB** (`http`'s body default) |
| Keepalive | — | Bun `sendPings` + `idleTimeout` | `c.Ping(ctx)` | manual | `ping_interval=20` | `sendPing` | `pingPeriod` | `KeepAliveInterval` (30 s) | **`withKeepAlive(KeepAlive)`**, on by default |
| Two halves | `readable` / `writable` | — | `Conn` is safe to share | `.split()` into sink and stream | — | `inbound` / `outbound` | `incoming` / `outgoing` | — | **`intoSplit() -> (Sender, Receiver)`** |
| JSON | — | — | `wsjson.Read/Write` | — | — | — | `sendSerialized` | — | **`sendJson`, `recvJson<T>`** (once std has JSON) |
| Broadcast | — | Bun `publish(topic)`, `subscribe` | — | — | `broadcast()` | — | — | — | **`Broadcast`** (phase 2) |

### What has converged

1. **Upgrading happens in an HTTP handler and returns a response.** Deno,
   Bun, axum, fastwebsockets, coder, Ktor and ASP.NET Core all do this. A
   separate WebSocket server, as Node's `ws` was first used, is the older
   model.
2. **The package is `websocket` and the type is `WebSocket`.** Go's `Conn`
   and Ktor's `WebSocketSession` are the main exceptions. `ws` is the name of
   one Node library, and it's also the URL scheme.
3. **Message-level API by default, with control frames hidden.** Pongs, close
   replies and fragment reassembly are automatic. tungstenite and Ktor, which
   still hand out control frames, are the outliers.
4. **Text is validated UTF-8 with no copy.** tungstenite moved to `Utf8Bytes`
   in 0.26, and Bun hands out a string view. Vertex does the same with a
   `Text` type over `Bytes`.
5. **Close codes are named constants, and new codes stay representable.**
   Applications send 4000–4999 and RFC 6455 keeps adding codes, so the type is
   a number with named constants (`http.StatusCode`'s pattern), not a closed
   enum.
6. **Safe defaults:**
   - A message size limit is always on. Defaults range from 1 MiB to 100 MiB.
     Vertex uses `http`'s 16 MiB so there's one number to remember.
   - The server checks `Origin`, to stop cross-site WebSocket hijacking.
     gorilla and coder reject cross-origin browsers by default.
   - Compression is off unless you ask for it: the server side of Node's
     `ws` and Bun both start with it off.
7. **Keepalive pings are built in.** Python `websockets` pings every 20 s and
   .NET every 30 s. Bun sends pings and has a 120 s idle timeout. Proxies and
   load balancers drop idle connections at about 60 s (nginx and AWS ALB), so
   a library without keepalive leaves every application to rediscover this.
8. **Writes wait when the peer is slow.** This is why `WebSocketStream` was
   added, and why Bun has a `drain` callback. `send` awaits the socket,
   instead of queueing without limit as the browser's `send` does.
9. **Two halves for full duplex.** axum and tungstenite (`split`), Ktor
   (`incoming`/`outgoing`) and Hummingbird (`inbound`/`outbound`) all have
   them.
10. **A sans-I/O protocol core.** tungstenite under tokio-tungstenite, `wsproto`
    under Python's servers, `websockets`' own sans-I/O layer.
11. **One API over HTTP/1.1, HTTP/2 (RFC 8441) and HTTP/3 (RFC 9220).** Chrome
    and Firefox use HTTP/2 WebSockets when the server offers them. Libraries
    that let the user build the `101` response by hand can't add these later
    without breaking it.

### Conventions `websocket` follows from Vertex's packages

| Convention | Where it comes from | In `websocket` |
| --- | --- | --- |
| A builder from `.new()`, then `with…` calls | `Client.new().withTimeout(…)`, `ClientConfig.new().withRoots(…)` | `ServerConfig.new().withProtocols(…)`, `ClientConfig.new().withHeader(…)` |
| `…Config` for long-lived shared settings, `…Options` for one call's arguments (the rule from `proposed_tls.md`) | `tls.ServerConfig`, `WindowOptions` | `ServerConfig` (shared by every connection), `ClientConfig` (kept for reconnects) |
| Package functions for the common case, `…With` for settings | `tls.connect`, `tls.connectWith`, `http.get` | `websocket.connect`, `websocket.connectWith`, `websocket.upgrade` |
| `…Blocking` for the blocking form of every async call | `http.getBlocking`, `tls.connectBlocking`, `win.nextBlocking` | `websocket.connectBlocking`, `ws.recvBlocking` |
| One `Error` with an `ErrorKind`, and a `Result<T>` alias | `http.Error`, `tls.Error`, `window.Result` | `websocket.Error`, `websocket.ErrorKind`, `websocket.Result<T>` |
| A connection type named after the package | `window.Window` | `websocket.WebSocket` |
| Status codes as a struct with `SCREAMING` consts | `StatusCode.OK`, `StatusCode.fromUint16` | `CloseCode.NORMAL`, `CloseCode.fromUint16` |
| Message-passing names from std's channels | `channel.Sender`, `Receiver`, `send`, `recv` | `ws.send`, `ws.recv`, `Sender`, `Receiver` |
| Pulled streams of things are `AsyncIterator` with `next()` | `win.next()`, `TcpListener.incoming()` | `WebSocket` and `Receiver` implement `AsyncIterator<Item = Result<Message>>` |
| `into…` to take a value apart | `TcpStream.intoSplit`, `Stream.intoInner` | `ws.intoSplit()` |
| `…Info` for facts about an open or finished connection | `tls.ConnectionInfo`, `req.tls()` | `CloseInfo`, `ws.tls()` |
| Byte limits end in `Bytes` | `withMaxBodyBytes`, `DEFAULT_MAX_BODY_BYTES` | `withMaxMessageBytes`, `DEFAULT_MAX_MESSAGE_BYTES` |
| Keepalive settings named like TCP's | `net.KeepAlive.new().withIdle(…).withInterval(…).withCount(…)` | `websocket.KeepAlive` with the same three settings |
| URLs come from `url` | `url.Url`, `url.IntoUrl`, `hostPort()` | `connect<U: IntoUrl>(url: U)` |
| A sans-I/O core with codec functions | `parseRequestHead`, `ChunkDecoder.decode`, `tls.Connection` | `websocket.Connection`, `parseFrameHeader`, `encodeFrameHeader`, `applyMask` |
| A `testing` sub-package | `window/testing`, `tls/testing` | `websocket/testing` |
| Secrets redact in `Debug` | `Identity`, `SecretBytes` | `ClientConfig` doesn't print `authorization` or `cookie` header values |

### Choices, and why

- **`websocket`, not `ws`, `net/websocket` or `http/websocket`.** It's the name
  Go, the RFC and most docs use. It's one word, like `http`, `tls` and `url`,
  and the repo already exists. A sub-package of `http` would let `http` keep
  the upgrade hook private. But `proposed_net.md` keeps it separate until the
  API settles, a public upgrade hook is useful on its own (section 3), and
  `http` users shouldn't fetch WebSocket code they don't use.
- **`WebSocket`, not `Conn`, `Stream` or `Session`.** In Vertex, `Stream`
  means bytes (`tls.Stream` is an `io.Reader`), and a WebSocket carries
  messages. `Conn` isn't a Vertex word. `WebSocket` is what the browser,
  Deno, Bun, axum and .NET call it. `window.Window` already accepts the
  repetition in `websocket.WebSocket`, and code usually imports the type by
  name (`import { WebSocket } from "websocket"`).
- **Not generic over the transport.** tokio-tungstenite's
  `WebSocketStream<MaybeTlsStream<TcpStream>>` ends up in every handler's
  signature. axum and coder hide it. `WebSocket` holds a boxed
  `Reader + Writer` (std already allows `Box<dyn Reader>`). One dynamic call
  per read or write is nothing next to a message. Code that wants a concrete
  type uses the sans-I/O `Connection`.
- **`upgrade`, not `accept`.** `tls`'s `config.accept(io)` and
  `Listener.accept()` already mean "server handshake over a stream you have".
  `ServerConfig.accept(io)` keeps that meaning here: read the HTTP request
  from a raw stream, for servers that don't use `http`, like tungstenite's
  `accept_async`. `upgrade(&req, f)` is the `http` integration, the word
  Deno, Bun, gorilla and axum use.
- **`send`/`recv`, as in std's channels, not `read`/`write`.** `read`
  and `write` are byte-stream words in std (`Reader.read`). axum, Python
  `websockets` and tokio's channels use `send`/`recv`.
- **`recv() -> Result<Option<Message>>`**, so `while let Some(m) = ws.recv().await?`
  is the read loop and a clean close ends it. The `AsyncIterator`, with
  `Option<Result<Message>>`, is for combinators and a future `for await`.
- **`Message` has only `Text` and `Binary`.** Code that wants pings and
  pongs uses `ws.ping(payload)` (built: sends; planned: waits for the pong
  and returns the round-trip time), or the sans-I/O `Event`. This follows coder, Hummingbird
  and Swift, and not tungstenite.
- **`ClientConfig` and `ServerConfig` share their names with `tls`.** Code
  that uses both writes `websocket.ClientConfig` and `tls.ClientConfig`, as Go
  code writes `tls.Config` next to `websocket.DialOptions`. Prefixing the
  names (`WebSocketClientConfig`) would break the ecosystem's pattern.

---

## 3. What `http` has to change first

The handler type is `Fn(Request) -> Future<Output = Response>`, and
`serveConnectionWith` keeps the stream and buffer to itself. There is no way
to take the connection over after a `101` today. The client has nothing
either. Big changes are fine at 0.1.0.

### Server: `Response.withUpgrade` and `http.Upgraded`

```vertex
// A 101 response carrying a hook. After writing it, `serveConnection` stops
// parsing HTTP on that connection. It wraps the stream, plus any bytes
// already read past the request head, in an `Upgraded`, and spawns the hook
// on the connection's executor (the same core under `http.serve`).
// (Built: the hook runs in the connection's own task, awaited.)
Response.switchingProtocols(protocol: &string) -> Response   // sets Connection: upgrade, Upgrade: …
Response.withUpgrade<F: FnOnce(Upgraded) -> Fut + Send + static, Fut: Future<Output = ()> + Send>(self, hook: F) -> Response

public struct Upgraded          // Reader + Writer over Box<dyn Reader + Writer + Send>
    tls() -> Option<&tls.ConnectionInfo>
    remoteAddress() -> Option<SocketAddress>   // not built yet
    // `read` returns any bytes `http` read past the request head before
    // reading the stream again, so none are lost.
```

- It works with every `serve…` form, including TLS, because they all go
  through `serveConnectionWith`. `io.duplex` tests get it for free.
- A hook on a response that isn't `101` is dropped, so a handler can't take
  over a connection by mistake.
- The pipelining write buffer is flushed before the hook runs. Bytes the
  client sent after the upgrade request are protocol bytes, not HTTP, and
  `Upgraded` hands them to the hook first.

These are the same pieces as hyper's `upgrade::on` and `Upgraded`, and Go's
`Hijacker` and `ResponseController`. HTTP `CONNECT` proxies and `h2c` need
them too.

### Client: `Client.upgrade`

```vertex
// Sends `req` with `Connection: upgrade`. Doesn't follow redirects (the
// WHATWG standard fails a redirected WebSocket handshake). Returns the
// response, and the stream if the status is 101.
Client.upgrade(&self, req: Request) -> HttpResult<(Response, Option<Upgraded>)>
```

`websocket.connect` builds on this, so client WebSockets reuse `http`'s
timeouts, TLS settings and (later) proxies. The same method gives
`proposed_net.md`'s proxy work its `CONNECT` tunnel.

### Move to the `url` package

`http/url.vs` gives way to `url.Url`, as planned in `proposed_net.md`:

- `Request.url()` returns a `url.Url`.
- `Client.get` and `Request.get` take `IntoUrl`.
- `socketAddress`, `hostHeader` and `requestTarget` become internal helpers.
- `resolve` is already on `url.Url`.

`url` already treats `ws` and `wss` as special schemes with default ports
80 and 443, and its README already says `websocket` takes `Url`.

### Smaller additions

| Item | Why |
| --- | --- |
| `Request.remoteAddress()` | Logging and rate limits per WebSocket client. `Upgraded` needs it anyway |
| `ErrorKind.UpgradeFailed` | A `101` with missing or wrong `Upgrade` and `Connection` headers |
| HTTP/2 extended `CONNECT` (RFC 8441) when HTTP/2 lands | `upgrade` hides it: `websocket.upgrade` returns `200` with a stream on HTTP/2, and `101` on HTTP/1.1 |

---

## 4. API outline

### In `websocket`

```vertex
// Server, from inside any http handler.
public func upgrade<F: FnOnce(WebSocket) -> Fut + Send + static, Fut: Future<Output = Result<()>> + Send>(req: &http.Request, session: F) -> http.Response
public func isUpgrade(req: &http.Request) -> bool          // for one path that serves both

// Client.
public async func connect<U: IntoUrl>(url: U) -> Result<WebSocket>
public async func connectWith<U: IntoUrl>(url: U, config: ClientConfig) -> Result<WebSocket>
// … and connectBlocking, connectWithBlocking.

public const DEFAULT_MAX_MESSAGE_BYTES: uint64 = 16 * 1024 * 1024

public struct ServerConfig      // immutable once built, an Arc inside, cheap to clone
    new() -> ServerConfig
    withProtocols(&[&string])               // the server's order of preference
    withAllowedOrigins(&[&string])          // "https://app.example.com", "https://*.example.com"; default: same host only
    withMaxMessageBytes(uint64)
    withKeepAlive(Option<KeepAlive>)        // default: KeepAlive.new()
    withCompression(Compression)            // phase 2; default Compression.None
    withCloseTimeout(Duration)              // waiting for the peer's close frame, 5 s
    upgrade<F>(&self, req: &http.Request, session: F) -> http.Response   // F as in websocket.upgrade
    accept<S: Reader + Writer + Send>(&self, io: S) -> Result<WebSocket>   // reads the HTTP request itself (async and Blocking)
    wrap(&self, io: http.Upgraded, protocol: Option<&string>) -> WebSocket   // handshake already done

public struct ClientConfig
    new() -> ClientConfig
    withProtocols(&[&string]), withHeader(name, value), withOrigin(&string)
    withTls(tls.ClientConfig), withTimeout(Duration)
    withMaxMessageBytes(uint64), withKeepAlive(Option<KeepAlive>), withCloseTimeout(Duration)
    withCompression(Compression)            // phase 2
    connect<U: IntoUrl, S: Reader + Writer + Send>(&self, url: U, io: S) -> Result<WebSocket>   // over a stream you opened
    wrap(&self, io: http.Upgraded, protocol: Option<&string>) -> WebSocket

public struct KeepAlive         // the shape of net.KeepAlive
    new() -> KeepAlive          // idle 30 s, interval 10 s, count 3: a dead peer is found within a minute
    withIdle(Duration), withInterval(Duration), withCount(uint32)

public struct WebSocket         // AsyncIterator<Item = Result<Message>> (planned)
    async recv(&mut self) -> Result<Option<Message>>
    async send(&mut self, msg: Message) -> Result<()>       // waits for the socket: backpressure
    async sendText(&mut self, text: &string) -> Result<()>
    async sendBinary(&mut self, bytes: Bytes) -> Result<()>
    async ping(&mut self, payload: &[uint8]) -> Result<()>   // planned: Result<Duration>, the round-trip time
    async close(&mut self, code: CloseCode, reason: &string) -> Result<()>   // sends, waits for the reply up to the close timeout; Ok if already closed
    protocol() -> Option<&string>
    tls() -> Option<&tls.ConnectionInfo>
    closeInfo() -> Option<CloseInfo>        // set once closed, by either side
    role() -> Role
    intoSplit(self) -> (Sender, Receiver)
    // … and each …Blocking on client-side WebSockets.

public struct Sender            // Clone + Send; whole messages, never interleaved
    send, sendText, sendBinary, ping, close
public struct Receiver          // AsyncIterator (planned); answers pings through the shared writer
    recv, closeInfo

public enum Message {
    Text(Text)
    Binary(Bytes)
}
    text(&string) -> Message, binary(Bytes) -> Message
    isText(), asText() -> Option<&string>, asBytes() -> &[uint8], intoBytes() -> Bytes, len()

public struct Text              // UTF-8 checked once, over Bytes; no copy
    asStr() -> &string, intoBytes() -> Bytes, fromBytes(Bytes), fromStatic(&static string), From<string>, From<&string>, Display

@derive(Clone, Copy, PartialEq, Eq, Debug)
public struct CloseCode
    NORMAL (1000), GOING_AWAY (1001), PROTOCOL_ERROR (1002), UNSUPPORTED_DATA (1003),
    NO_STATUS (1005, never sent), ABNORMAL (1006, never sent), INVALID_PAYLOAD (1007),
    POLICY_VIOLATION (1008), MESSAGE_TOO_BIG (1009), MANDATORY_EXTENSION (1010),
    INTERNAL_ERROR (1011), SERVICE_RESTART (1012), TRY_AGAIN_LATER (1013), BAD_GATEWAY (1014)
    fromUint16(code) -> Result<CloseCode>   // 1000–4999, minus reserved codes
    asUint16(), isApplication()              // 4000–4999

public struct CloseInfo         // like the browser's CloseEvent
    code() -> CloseCode, reason() -> &string
    wasClean() -> bool          // both close frames were exchanged
    byPeer() -> bool

public enum Compression { None, Deflate }   // permessage-deflate (RFC 7692), phase 2

public enum ErrorKind {
    Io                  // the transport failed
    Http                // the handshake request failed; `httpError()`
    Tls                 // `tlsError()`
    InvalidUrl          // not ws/wss/http/https, a fragment, or unparsable
    Rejected            // the server answered something other than 101; `response()`
    Handshake           // a 101 with a wrong Sec-WebSocket-Accept, protocol or extension
    Protocol            // a bad frame from the peer; we closed with 1002
    InvalidUtf8         // a text message that isn't UTF-8; we closed with 1007
    MessageTooBig       // over the limit; we closed with 1009
    TimedOut            // the handshake, keepalive or close timed out
    ClosedAbnormally    // the transport ended with no close frame (1006)
    Closed              // a send after the connection closed
}
```

### The sans-I/O core

```vertex
import { Connection, Event } from "websocket"

var conn = Connection.new(Role.Client, maxMessageBytes)   // or Role.Server; after the handshake
conn.receive(&mut fromPeer)?            // consumes whole frames, leaves the rest
while let Some(event) = conn.nextEvent() {
    match event {
        Event.Message(msg) => …
        Event.Ping(payload) => …        // a pong is already queued
        Event.Pong(payload) => …
        Event.Close(info) => …          // the close reply is already queued
    }
}
conn.send(Message.text("hi"))?
conn.transmit(&mut toPeer)?             // the bytes to write
```

`WebSocket`, `Sender`/`Receiver`, the blocking forms and the tests are thin
layers over `Connection`. The codec underneath matches `http`'s:

- `parseFrameHeader(buf) -> Result<Option<(FrameHeader, uint)>>`
- `encodeFrameHeader`
- `applyMask(key, &mut bytes)`, with SWAR 8 bytes at a time and SIMD where
  Obsidian has it
- `Opcode`
- The handshake helpers: `acceptKey(clientKey) -> string`,
  `handshakeRequest`, `checkHandshakeResponse`

`Sec-WebSocket-Accept` needs SHA-1. It comes from `crypto/insecure`,
because RFC 6455 doesn't use it for security, and `crypto` is already
fetched with `http`.

### `websocket/testing`

```vertex
public func pair() -> (WebSocket, WebSocket)                 // over io.duplex, handshake skipped
public async func connect<F, Fut>(app: &F, path: &string) -> Result<WebSocket>   // F is any http handler; a real handshake through http
```

---

## 5. Defaults, and what it never does

**Defaults**

- 16 MiB message limit. Fragmented messages count as a whole.
- Keepalive is on for both sides. After 30 s with nothing read, it pings
  every 10 s. Three pings with no reply close the connection with
  `TimedOut`. Any frame from the peer counts as a reply.
- Server origin check: browsers (which send `Origin`) must match the `Host`
  or `withAllowedOrigins`. Clients without `Origin` are allowed.
- Compression is off. With `Compression.Deflate`, no context takeover by
  default, so memory per connection stays small.
- The close handshake waits 5 s for the peer, then drops the transport.
- Subprotocols: the server picks its first protocol that the client offered.
  If none match, the connection opens without one, as RFC 6455 says.
  `ws.protocol()` is `None`, and the session decides what to do.

**Never**

- Unmasked client frames, or masked server frames (both are rejected).
- Text that isn't UTF-8, checked as fragments arrive, not only at the end.
- Control frames over 125 bytes, or fragmented control frames.
- Sending close codes 1005, 1006 or 1015.
- Following redirects on the handshake.
- WebSocket protocol versions before 13 (hixie-76).

---

## 6. Ideas from end use

What people build with WebSockets, and what each needs:

| Use | Needs | In this proposal |
| --- | --- | --- |
| Chat and presence | Fan-out to many sockets, rooms | `Sender: Clone`, then `Broadcast` (phase 2) |
| Live dashboards and feeds | Slow consumers mustn't fill memory | `send` waits; `Broadcast` drops or closes laggards (`TRY_AGAIN_LATER`) |
| GraphQL subscriptions, JSON-RPC | Subprotocol negotiation, JSON | `withProtocols`, `sendJson`/`recvJson` |
| Multiplayer games | Low latency, binary | `sendBinary`, `TCP_NODELAY`, frames written straight from `Bytes` with `writev` |
| Exchange and market feeds (clients) | Reconnects, keepalive, big bursts | `ClientConfig` reused across reconnects, keepalive on, 16 MiB limit |
| LLM token streaming, collaborative editors | Many small text messages | `Text` with no copy; messages queued by several `Sender`s go out in one write |
| Behind nginx or a cloud load balancer | Survive 60 s idle timeouts | Keepalive on by default |
| Browser apps on the same site | CSWSH protection | Origin check on by default |

`Broadcast` (phase 2) encodes a message's frame once and writes the same
bytes to every member, as Bun's `publish` and uWebSockets do. It matters most
with compression on, where each message would otherwise be compressed once
per member:

```vertex
let room = Broadcast.new()                  // or Broadcast.withCapacity(n) per member queue
let member = room.join(sender)              // leaves on drop
room.send(Message.text("joined")).await     // one encode, N writes
```

---

## 7. The README pitch

Written now, so the work aims at it:

> Official WebSocket package for Vertex: RFC 6455 client and server on top
> of `http` and `tls`.
>
> - **A route in your `http` server.** `websocket.upgrade(&req, session)` returns
>   a `Response`, so routing, auth and TLS stay where they are. Sessions run
>   on the connection's core under `http.serve`'s thread-per-core server.
> - **Messages, not frames.** `while let Some(msg) = ws.recv().await?` is the whole
>   loop. Pings, pongs, fragments and the close handshake are handled for you.
> - **Safe by default.** Message size limit, `Origin` check, keepalive pings
>   and UTF-8 validation are all on.
> - **No copies.** Text and binary messages share the read buffer (`Bytes`,
>   `Text`). Masking runs 8 bytes at a time, and broadcasts encode once.
> - **Sans-I/O core.** `Connection` runs without sockets, for tests, fuzzing
>   and your own transports.
> - **100% on the Autobahn test suite**, client and server.

---

## 8. Phases

**Phase 1: it works, and it's correct.** Built, except where marked.
- `http`:
  - `Response.withUpgrade`, `Upgraded`, `Client.upgrade`.
  - The switch to the `url` package (client side and redirects).
  - `Request.remoteAddress`. *Not built.*
- `websocket`:
  - `Connection` and the frame codec.
  - `WebSocket`, `Sender`, `Receiver`.
  - `upgrade`, `isUpgrade`, `ServerConfig.accept`.
  - `connect`, `connectWith` and their blocking forms.
  - Keepalive, limits, origin check, subprotocols, close handshake.
  - `websocket/testing`.
- Examples:
  - In `websocket`: `echo-server`, `client`, `chat` (split + clone),
    `blocking-client`.
  - In `http`: an upgrade example that uses the raw hook, with no
    `websocket`. *A README snippet for now; no example program.*
- Still to do: `AsyncIterator` and the round-trip time from `ping`, both
  waiting on compiler support; the Autobahn suite.

**Phase 2: production servers.**
- `Broadcast`.
- `permessage-deflate`, once a `compress` package exists.
- Streaming large messages: `ws.writer(kind)` returns an `io.Writer` that
  sends fragments, and `ws.reader()` returns an `io.Reader` for one message,
  as `coder/websocket` does.
- `sendJson` and `recvJson<T>`, once std has `encoding/json`.
- Client proxies through `http`'s `CONNECT` support.
- Benchmarks against tokio-tungstenite, fastwebsockets, uWebSockets, Bun,
  Node `ws` and `coder/websocket`, with the same table as `http`'s README.

**Phase 3**
- WebSockets over HTTP/2 (RFC 8441), then HTTP/3 (RFC 9220). `upgrade` and
  `connect` don't change.
- WebTransport is a separate package on `http/h3`, not a `websocket`
  feature.

**Testing throughout**
- The Autobahn test suite (fuzzingclient and fuzzingserver) in CI, as
  tungstenite, `ws`, uWebSockets and `websockets` publish.
- Fuzzing `Connection.receive` and `parseFrameHeader`.
- Interop with Chrome and Firefox (a test page against the server),
  `websocat`, Node `ws` and `coder/websocket`.

---

## 9. Open questions

| # | Question | Recommendation |
| --- | --- | --- |
| 1 | Its own repo, or `http/websocket`? | Its own repo and package `websocket` (the repo exists), as `proposed_net.md` says. Reconsider at 1.0 |
| 2 | `recv`/`send`, or `next`/`send` (to match `window`)? | `recv`/`send`, as in std's channels, plus `AsyncIterator.next()`. A window's events never end with an error. A socket's do, hence `Result<Option<…>>` |
| 3 | Should `Message` include `Ping`, `Pong` and `Close`? | No. `ws.ping()` will cover measuring the round trip. `Event` in the sans-I/O core has all of them |
| 4 | Should `Text` live in std (`bytes.Utf8Bytes`) instead? | Yes, eventually. `http` bodies, JSON and `Response.text()` would use it. Start in `websocket`, move when a second user appears |
| 5 | Keepalive on by default on the client too? | Yes. Python `websockets` and .NET do. Clients behind NAT are the ones that get dropped |
| 6 | A `websocket.serve(addr, session)` shortcut, as Bun's one-callback server? | No. `http.serve` with a handler is two lines, and keeps one way to serve |
| 7 | Should `upgrade` take the session as a callback, or return `(Response, Future<WebSocket>)` as Deno and fastwebsockets do? | Callback (axum's `on_upgrade`). The socket exists only after the `101` is written. With a pair, awaiting the socket before returning the response hangs the handler; a callback can't get that order wrong |
| 8 | Should a session error close with 1011 and say why in the reason? | 1011 with an empty reason. Error text can leak internals. Log it on the server instead |
| 9 | Two `ClientConfig`s (`tls` and `websocket`) in one file? | Import the packages and qualify (`websocket.ClientConfig`), as Go does with `tls.Config` |
