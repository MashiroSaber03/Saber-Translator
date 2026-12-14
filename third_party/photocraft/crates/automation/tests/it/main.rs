//! The crate's integration tests, linked into one test binary.

mod agent_tasks;
mod agent_tasks_extended;
mod agent_tasks_more;
mod bridge;
mod bridge_token;
mod gpu_backend;
mod inactive_save;
mod krita;
mod layered_save_dirty;
mod linked_save_bytes;
mod mcp;
mod mcp_live;
mod mcp_wait;
mod mcp_wire;
mod missing_font_warnings;
mod native_full_composite;
mod native_save_name;
mod openraster;
mod raw_defaults;
mod read_roots;
mod renderer_save;
mod save_snapshot;
mod smart_filter_authorization;
mod smart_filter_stack_cache;

// Shared by smart_filter_authorization and smart_filter_stack_cache.
#[path = "../support/smart_filter_fixture.rs"]
mod smart_filter_fixture;
