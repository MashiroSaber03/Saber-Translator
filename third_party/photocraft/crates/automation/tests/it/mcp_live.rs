//! Plain `photocraft-cli mcp` with agents allowed (the ArtCraft Launcher's switch): the MCP server finds the desktop
//! app through its connection file before every call, follows it to a new port and token, and
//! applies the closed-app choice (start it, headless, or an error) when no app answers.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use craft::automation::agents::{self, Connection};
use photocraft_automation::PhotocraftMcp;
use photocraft_automation::live::LiveConfig;
use photocraft_engine::prefs::WhenAppClosed;
use rmcp::model::{CallToolRequestParams, CallToolResult, ClientConfig, ReadResourceRequestParams};
use rmcp::service::{NotificationContext, RunningService};
use rmcp::{ClientHandler, RoleClient, ServiceExt};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use super::mcp::HEADLESS_FILE_TOOLS;

#[derive(Clone, Default)]
struct Client(Option<mpsc::UnboundedSender<()>>);
impl ClientHandler for Client {
    fn get_info(&self) -> ClientConfig {
        ClientConfig::default()
    }

    async fn on_tool_list_changed(&self, _: NotificationContext<RoleClient>) {
        if let Some(sender) = &self.0 {
            let _ = sender.send(());
        }
    }
}

async fn connect(server: PhotocraftMcp) -> RunningService<RoleClient, Client> {
    connect_with_client(server, Client::default()).await
}

async fn connect_with_client(server: PhotocraftMcp, client: Client) -> RunningService<RoleClient, Client> {
    let (s, c) = tokio::io::duplex(1 << 20);
    tokio::spawn(async move {
        if let Ok(running) = server.serve(s).await {
            let _ = running.waiting().await;
        }
    });
    client.serve(c).await.expect("client init")
}

async fn call(client: &RunningService<RoleClient, Client>, name: &str, args: Value) -> CallToolResult {
    let mut p = CallToolRequestParams::new(name.to_owned());
    if let Value::Object(m) = args {
        p = p.with_arguments(m);
    }
    client.call_tool(p).await.expect("call_tool transport")
}

fn text(r: &CallToolResult) -> String {
    r.content.iter().filter_map(|c| c.as_text()).map(|t| t.text.clone()).collect::<Vec<_>>().join("\n")
}

fn assert_gui_unavailable(result: &CallToolResult, tool: &str) {
    assert_eq!(result.is_error, Some(true));
    let message = text(result);
    assert!(message.contains(tool) && message.contains("running headless"), "{message}");
    assert!(message.contains("Save any headless work you want to keep before restarting"), "{message}");
    assert!(message.contains("Open PhotoCraft with agent connections allowed") && message.contains("restart this MCP session"), "{message}");
    assert!(!message.contains("--control") && !message.contains("--bridge"), "{message}");
}

fn settings_dir(tag: &str) -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!("pc-mcp-live-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn prefs(dir: &Path, integrations: Value) {
    std::fs::write(dir.join("preferences.json"), json!({"integrations": integrations}).to_string()).unwrap();
}

/// A desktop app as `mcp` sees it: a control server on a free port with a fresh token, its
/// connection file published in `dir`. `ui.inspect` answers with `name`. [`quit`] stops it.
struct FakeApp {
    port: u16,
    stop: Arc<std::sync::atomic::AtomicBool>,
}

fn fake_app(dir: &Path, name: &'static str) -> FakeApp {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let token_file = dir.join(agents::TOKEN_FILE);
    let token = photocraft_automation::security::replace_token_file(&token_file).unwrap();
    agents::write_connection(dir, &Connection::new(port, token_file, "PhotoCraft test")).unwrap();
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stopped = stop.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            if stopped.load(Ordering::SeqCst) {
                break;
            }
            let token = token.clone();
            std::thread::spawn(move || {
                let mut out = stream.try_clone().unwrap();
                // The app's own handshake (challenge or token), as the app's control server runs it.
                let mut handshake = photocraft_automation::security::ServerHandshake::new();
                let mut authenticated = false;
                for line in BufReader::new(stream).lines() {
                    let Ok(line) = line else { break };
                    if !authenticated {
                        let (reply, step) = handshake.reply(&line, &token);
                        authenticated = step == photocraft_automation::security::AuthStep::Authenticated;
                        if writeln!(out, "{reply}").is_err() || step == photocraft_automation::security::AuthStep::Rejected {
                            break;
                        }
                        continue;
                    }
                    let req: Value = serde_json::from_str(&line).unwrap();
                    let id = req["id"].clone();
                    let reply = match req["method"].as_str().unwrap_or("") {
                        "ui.inspect" => json!({"id": id, "ok": true, "result": {"app": name}}),
                        m => json!({"id": id, "ok": false, "error": format!("unexpected {m}")}),
                    };
                    if writeln!(out, "{reply}").is_err() {
                        break;
                    }
                }
            });
        }
    });
    FakeApp { port, stop }
}

/// The fake app quits: its port stops accepting (connections already open end with the test).
fn quit(app: FakeApp) {
    app.stop.store(true, Ordering::SeqCst);
    let _ = std::net::TcpStream::connect(("127.0.0.1", app.port));
    while agents::probe(app.port, Duration::from_millis(200)) {
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn live(dir: &Path, when_closed: Option<WhenAppClosed>) -> LiveConfig {
    let mut c = LiveConfig::new(dir.to_path_buf());
    c.when_closed = when_closed;
    c.launch_timeout = Duration::from_secs(10);
    // The machine's own ArtCraft Launcher and feature flags stay out of the tests: agents are
    // allowed exactly when the test's preferences say so (as without the AI-MCP flag).
    c.allowed = |i| i.connect_agents;
    // Nor the machine's own Documents folder: tests that want a default agent folder set one.
    c.default_folder = None;
    c
}

fn answer(r: &CallToolResult) -> Value {
    assert_eq!(r.is_error, Some(false), "{}", text(r));
    serde_json::from_str(&text(r)).unwrap()
}

fn shown(p: &Path) -> Value {
    json!(p.to_string_lossy())
}

/// A closed app, agents allowed, "headless", no folders set: the session opens and saves in the
/// default agent folder, and `agent_folders` says so. A folder the person set wins.
#[tokio::test(flavor = "multi_thread")]
async fn agent_folders_names_the_default_agent_folder_of_a_headless_session() {
    let dir = settings_dir("folders-headless");
    let default = dir.join("Agents").join("PhotoCraft");
    prefs(&dir, json!({"connectAgents": true, "whenAppClosed": "headless"}));
    let mut config = live(&dir, None);
    config.default_folder = Some(default.clone());
    let client = connect(PhotocraftMcp::live(config)).await;
    assert!(client.list_all_tools().await.unwrap().iter().any(|t| t.name == "agent_folders"));
    let a = answer(&call(&client, "agent_folders", json!({})).await);
    assert_eq!(a, json!({"read_folder": shown(&default), "write_folder": shown(&default)}));
    assert!(default.is_dir(), "the default agent folder is created");
    // The session really uses it: a new document saves there.
    assert_eq!(call(&client, "doc_new", json!({"width": 4, "height": 4})).await.is_error, Some(false));
    let r = call(&client, "doc_save", json!({"path": "out.png"})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    assert!(default.join("out.png").is_file());
    client.cancel().await.unwrap();

    let own = dir.join("mine");
    std::fs::create_dir_all(&own).unwrap();
    prefs(&dir, json!({"connectAgents": true, "whenAppClosed": "headless", "writeRoot": own.to_string_lossy()}));
    let mut config = live(&dir, None);
    config.default_folder = Some(default.clone());
    let client = connect(PhotocraftMcp::live(config)).await;
    let a = answer(&call(&client, "agent_folders", json!({})).await);
    assert_eq!(a, json!({"read_folder": shown(&default), "write_folder": shown(&own)}));
    // No arguments: anything else is refused, not ignored.
    assert!(client.call_tool(CallToolRequestParams::new("agent_folders").with_arguments(json!({"x": 1}).as_object().unwrap().clone())).await.is_err());
    client.cancel().await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Calls going to the open window: `agent_folders` names the window's folders, its saved ones
/// with the default for an empty setting, as its agent link opens them.
#[tokio::test(flavor = "multi_thread")]
async fn agent_folders_names_the_open_windows_folders() {
    let dir = settings_dir("folders-window");
    let default = dir.join("Agents").join("PhotoCraft");
    let own = dir.join("in");
    prefs(&dir, json!({"connectAgents": true, "whenAppClosed": "error", "readRoot": own.to_string_lossy()}));
    let app = fake_app(&dir, "window");
    let mut config = live(&dir, None);
    config.default_folder = Some(default.clone());
    let client = connect(PhotocraftMcp::live(config)).await;
    let a = answer(&call(&client, "agent_folders", json!({})).await);
    assert_eq!(a, json!({"read_folder": shown(&own), "write_folder": shown(&default)}));
    client.cancel().await.unwrap();
    quit(app);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `--headless` with root flags: `agent_folders` names them, every read root in lookup order.
#[tokio::test(flavor = "multi_thread")]
async fn agent_folders_names_the_root_flags_of_a_headless_session() {
    let dir = settings_dir("folders-flags");
    let (a_in, b_in, out) = (dir.join("a"), dir.join("b"), dir.join("out"));
    for d in [&a_in, &b_in, &out] {
        std::fs::create_dir_all(d).unwrap();
    }
    let workspace = photocraft_automation::AuthorizedWorkspace::with_read_roots([a_in.as_path(), b_in.as_path()], Some(&out)).unwrap();
    let client = connect(PhotocraftMcp::headless_with_workspace(workspace)).await;
    let a = answer(&call(&client, "agent_folders", json!({})).await);
    assert_eq!(a, json!({"read_folder": shown(&a_in), "write_folder": shown(&out), "read_folders": [shown(&a_in), shown(&b_in)]}));
    client.cancel().await.unwrap();

    let client = connect(PhotocraftMcp::headless_with_workspace(photocraft_automation::AuthorizedWorkspace::default())).await;
    assert_eq!(answer(&call(&client, "agent_folders", json!({})).await), json!({"read_folder": null, "write_folder": null}));
    client.cancel().await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_closed_app_is_a_tool_error_that_says_what_to_do() {
    let dir = settings_dir("closed");
    prefs(&dir, json!({"connectAgents": true}));
    let client = connect(PhotocraftMcp::live(live(&dir, Some(WhenAppClosed::Error)))).await;
    // The tool list doesn't need the app.
    assert!(client.list_all_tools().await.unwrap().iter().any(|t| t.name == "ui_inspect"));
    let r = call(&client, "command_list", json!({})).await;
    assert_eq!(r.is_error, Some(true));
    assert!(text(&r).contains("isn't running"), "{}", text(&r));
    // A connection file left by a crashed app (nothing listens) counts as closed.
    let gone = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = gone.local_addr().unwrap().port();
    drop(gone);
    agents::write_connection(&dir, &Connection::new(port, dir.join(agents::TOKEN_FILE), "PhotoCraft test")).unwrap();
    let r = call(&client, "ui_inspect", json!({})).await;
    assert!(text(&r).contains("isn't running"), "{}", text(&r));
    client.cancel().await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn follows_the_app_across_restarts_on_new_ports_and_tokens() {
    let dir = settings_dir("follow");
    prefs(&dir, json!({"connectAgents": true, "whenAppClosed": "error"}));
    let client = connect(PhotocraftMcp::live(live(&dir, None))).await;
    let first = fake_app(&dir, "first");
    let r = call(&client, "ui_inspect", json!({})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    assert!(text(&r).contains("first"));
    // Restart: another port, a new token.
    quit(first);
    let second = fake_app(&dir, "second");
    let r = call(&client, "ui_inspect", json!({})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    assert!(text(&r).contains("second"), "{}", text(&r));
    quit(second);
    std::fs::remove_file(dir.join(agents::CONNECTION_FILE)).unwrap();
    let r = call(&client, "ui_inspect", json!({})).await;
    assert_eq!(r.is_error, Some(true));
    client.cancel().await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn launch_starts_the_app_once_and_only_when_agents_may_connect() {
    let dir = settings_dir("launch");
    let launches = Arc::new(AtomicUsize::new(0));
    let apps = Arc::new(std::sync::Mutex::new(Vec::new()));
    let config = |dir: &Path| {
        let mut c = live(dir, Some(WhenAppClosed::Launch));
        let (launches, apps, dir) = (launches.clone(), apps.clone(), dir.to_path_buf());
        c.launch = Some(Box::new(move || {
            launches.fetch_add(1, Ordering::SeqCst);
            let (apps, dir) = (apps.clone(), dir.clone());
            // The app takes a moment to start listening.
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(300));
                apps.lock().unwrap().push(fake_app(&dir, "launched"));
            });
            Ok(())
        }));
        c
    };
    // Agents not allowed: the app would never listen, so it isn't started; the session works
    // without a window, as `mcp` always did.
    let client = connect(PhotocraftMcp::live(config(&dir))).await;
    let r = call(&client, "ui_inspect", json!({})).await;
    assert_gui_unavailable(&r, "ui_inspect");
    let r = call(&client, "command_list", json!({})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    assert_eq!(launches.load(Ordering::SeqCst), 0);
    client.cancel().await.unwrap();

    // The ArtCraft Launcher's switch is the consent: the app is started on it alone.
    let mut c = config(&dir);
    c.allowed = |_| true;
    let client = connect(PhotocraftMcp::live(c)).await;
    let tools = client.list_all_tools().await.unwrap();
    for (name, _) in HEADLESS_FILE_TOOLS {
        assert!(!tools.iter().any(|tool| tool.name == name), "{name}");
    }
    assert_eq!(launches.load(Ordering::SeqCst), 0, "listing tools must leave the app closed");
    let r = call(&client, "ui_inspect", json!({})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    assert_eq!(launches.load(Ordering::SeqCst), 1);
    client.cancel().await.unwrap();
    for app in apps.lock().unwrap().drain(..) {
        quit(app);
    }
    launches.store(0, Ordering::SeqCst);

    prefs(&dir, json!({"connectAgents": true}));
    let client = connect(PhotocraftMcp::live(config(&dir))).await;
    // Two calls at once start one app.
    let (a, b) = tokio::join!(call(&client, "ui_inspect", json!({})), call(&client, "ui_inspect", json!({})));
    for r in [a, b] {
        assert_eq!(r.is_error, Some(false), "{}", text(&r));
        assert!(text(&r).contains("launched"));
    }
    assert_eq!(launches.load(Ordering::SeqCst), 1);
    client.cancel().await.unwrap();
    for app in apps.lock().unwrap().drain(..) {
        quit(app);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_launch_that_never_listens_times_out_with_advice() {
    let dir = settings_dir("timeout");
    prefs(&dir, json!({"connectAgents": true}));
    let mut c = live(&dir, Some(WhenAppClosed::Launch));
    c.launch_timeout = Duration::from_millis(600);
    c.launch = Some(Box::new(|| Ok(())));
    let client = connect(PhotocraftMcp::live(c)).await;
    let r = call(&client, "ui_inspect", json!({})).await;
    assert_eq!(r.is_error, Some(true));
    assert!(text(&r).contains("didn't accept agents"), "{}", text(&r));
    // A launcher that fails says so.
    let mut c = live(&dir, Some(WhenAppClosed::Launch));
    c.launch = Some(Box::new(|| Err("no such file".into())));
    let client2 = connect(PhotocraftMcp::live(c)).await;
    let r = call(&client2, "ui_inspect", json!({})).await;
    assert!(text(&r).contains("couldn't start PhotoCraft: no such file"), "{}", text(&r));
    // No launcher (Flatpak, the app not installed beside the CLI): ask the user.
    let client3 = connect(PhotocraftMcp::live(live(&dir, Some(WhenAppClosed::Launch)))).await;
    let r = call(&client3, "ui_inspect", json!({})).await;
    assert!(text(&r).contains("open PhotoCraft"), "{}", text(&r));
    for c in [client, client2, client3] {
        c.cancel().await.unwrap();
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn live_file_tool_catalog_changes_when_a_resource_read_selects_headless() {
    let dir = settings_dir("file-tool-catalog");
    prefs(&dir, json!({"connectAgents": true, "whenAppClosed": "headless"}));
    let app = fake_app(&dir, "desktop");
    let (sender, mut changes) = mpsc::unbounded_channel();
    let client = connect_with_client(PhotocraftMcp::live(live(&dir, None)), Client(Some(sender))).await;
    let info = client.peer_info().unwrap();
    assert_eq!(info.capabilities.tools.as_ref().and_then(|tools| tools.list_changed), Some(true));
    let before = client.list_tools(None).await.unwrap();
    assert_eq!(before.ttl_ms, Some(0));
    for (name, _) in HEADLESS_FILE_TOOLS {
        assert!(!before.tools.iter().any(|tool| tool.name == name), "{name}");
    }

    let result = call(&client, "doc_place", json!({"path": "example.png"})).await;
    assert_eq!(result.is_error, Some(true));
    assert!(text(&result).contains("headless"), "{}", text(&result));
    let desktop_tools = client.list_all_tools().await.unwrap();
    for (name, _) in HEADLESS_FILE_TOOLS {
        assert!(!desktop_tools.iter().any(|tool| tool.name == name), "{name}");
    }
    assert!(changes.try_recv().is_err());
    quit(app);

    client.read_resource(ReadResourceRequestParams::new("photocraft://commands")).await.unwrap();
    tokio::time::timeout(Duration::from_secs(5), changes.recv()).await.unwrap().unwrap();
    let headless_tools = client.list_all_tools().await.unwrap();
    for (name, _) in HEADLESS_FILE_TOOLS {
        assert!(headless_tools.iter().any(|tool| tool.name == name), "{name}");
    }
    client.cancel().await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread")]
async fn headless_uses_the_app_folders_and_stays_headless() {
    let dir = settings_dir("headless");
    let work = dir.join("work");
    std::fs::create_dir_all(&work).unwrap();
    prefs(&dir, json!({"connectAgents": true, "whenAppClosed": "headless", "writeRoot": work.to_string_lossy()}));
    let client = connect(PhotocraftMcp::live(live(&dir, None))).await;
    let r = call(&client, "doc_new", json!({"width": 8, "height": 8})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    let r = call(&client, "doc_save", json!({"path": "out.pcraft"})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    assert!(work.join("out.pcraft").exists(), "saved into the app's write folder");
    // No read folder was chosen: reads are refused.
    let r = call(&client, "doc_open", json!({"path": "out.pcraft"})).await;
    assert_eq!(r.is_error, Some(true));
    let r = call(&client, "control_call", json!({"method": "ui.inspect"})).await;
    assert_gui_unavailable(&r, "control_call");
    // The app starting later doesn't move the documents away from the agent.
    let app = fake_app(&dir, "late");
    let r = call(&client, "ui_inspect", json!({})).await;
    assert_gui_unavailable(&r, "ui_inspect");
    let r = call(&client, "session_list", json!({})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    client.cancel().await.unwrap();
    quit(app);
    // A folder that doesn't exist is a clear error, not a crash.
    prefs(&dir, json!({"connectAgents": true, "whenAppClosed": "headless", "readRoot": dir.join("missing").to_string_lossy()}));
    std::fs::remove_file(dir.join(agents::CONNECTION_FILE)).unwrap();
    let client = connect(PhotocraftMcp::live(live(&dir, None))).await;
    let r = call(&client, "command_list", json!({})).await;
    assert_eq!(r.is_error, Some(true));
    assert!(text(&r).contains("agent folders"), "{}", text(&r));
    client.cancel().await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Agents allowed, app closed, headless: a root flag given to `mcp` replaces the app's folder for
/// its own direction only; the other direction still falls back to the app's folder.
#[tokio::test(flavor = "multi_thread")]
async fn headless_root_flags_override_each_direction_on_their_own() {
    let dir = settings_dir("headless-override");
    let (app_read, app_write, given) = (dir.join("app-read"), dir.join("app-write"), dir.join("given"));
    for d in [&app_read, &app_write, &given] {
        std::fs::create_dir_all(d).unwrap();
    }
    prefs(&dir, json!({"connectAgents": true, "whenAppClosed": "headless", "readRoot": app_read.to_string_lossy(), "writeRoot": app_write.to_string_lossy()}));
    // Only the write root is given: saves go there, reads still come from the app's read folder.
    let mut c = live(&dir, None);
    c.write_root = Some(given.clone());
    let client = connect(PhotocraftMcp::live(c)).await;
    let r = call(&client, "doc_new", json!({"width": 8, "height": 8})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    let r = call(&client, "doc_save", json!({"path": "out.pcraft"})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    assert!(given.join("out.pcraft").exists(), "saved into the given write root");
    assert!(!app_write.join("out.pcraft").exists(), "not into the app's write folder");
    std::fs::copy(given.join("out.pcraft"), app_read.join("in.pcraft")).unwrap();
    let r = call(&client, "doc_open", json!({"path": app_read.join("in.pcraft").to_string_lossy()})).await;
    assert_eq!(r.is_error, Some(false), "the app's read folder still applies: {}", text(&r));
    client.cancel().await.unwrap();
    // Only a read root is given: it replaces the app's read folder; saves still go to the app's write folder.
    let mut c = live(&dir, None);
    c.read_roots = vec![given.clone()];
    let client = connect(PhotocraftMcp::live(c)).await;
    let r = call(&client, "doc_open", json!({"path": app_read.join("in.pcraft").to_string_lossy()})).await;
    assert_eq!(r.is_error, Some(true), "the app's read folder is replaced by the given one");
    let r = call(&client, "doc_open", json!({"path": given.join("out.pcraft").to_string_lossy()})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    let r = call(&client, "doc_save", json!({"path": "again.pcraft"})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    assert!(app_write.join("again.pcraft").exists(), "saved into the app's write folder");
    client.cancel().await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

/// Agents not allowed: `mcp` serves a session without a window as it always did, with only the
/// folders given to the command (the app's own folders are for agents the person let in), never
/// starts the app, and prepares the session as the command asked (`--gpu`).
#[tokio::test(flavor = "multi_thread")]
async fn without_consent_mcp_is_headless_with_its_own_folders() {
    static PREPARED: AtomicUsize = AtomicUsize::new(0);
    let dir = settings_dir("no-consent");
    let (app_folder, given) = (dir.join("app-folder"), dir.join("given"));
    std::fs::create_dir_all(&app_folder).unwrap();
    std::fs::create_dir_all(&given).unwrap();
    prefs(&dir, json!({"whenAppClosed": "launch", "writeRoot": app_folder.to_string_lossy()}));
    let launches = Arc::new(AtomicUsize::new(0));
    let config = |write_root: Option<PathBuf>| {
        let mut c = live(&dir, None);
        c.write_root = write_root;
        let launches = launches.clone();
        c.launch = Some(Box::new(move || {
            launches.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }));
        c.prepare_headless = Some(Box::new(|_| {
            PREPARED.fetch_add(1, Ordering::SeqCst);
        }));
        c
    };
    let client = connect(PhotocraftMcp::live(config(None))).await;
    let r = call(&client, "doc_new", json!({"width": 8, "height": 8})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    let r = call(&client, "doc_save", json!({"path": "out.pcraft"})).await;
    assert_eq!(r.is_error, Some(true), "the app's folder isn't granted without consent");
    assert!(!app_folder.join("out.pcraft").exists());
    client.cancel().await.unwrap();
    let client = connect(PhotocraftMcp::live(config(Some(given.clone())))).await;
    call(&client, "doc_new", json!({"width": 8, "height": 8})).await;
    let r = call(&client, "doc_save", json!({"path": "out.pcraft"})).await;
    assert_eq!(r.is_error, Some(false), "{}", text(&r));
    assert!(given.join("out.pcraft").exists(), "the command's own root is used");
    client.cancel().await.unwrap();
    assert_eq!(launches.load(Ordering::SeqCst), 0, "never started without consent");
    assert_eq!(PREPARED.load(Ordering::SeqCst), 2, "each headless session is prepared once");
    let _ = std::fs::remove_dir_all(&dir);
}
