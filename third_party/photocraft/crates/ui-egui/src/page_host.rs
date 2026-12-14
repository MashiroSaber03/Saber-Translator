//! A single document owned by the embedding manga page. The same command filter
//! applies to the menu, shortcuts and commands sent directly by the host.

use crate::{PhotocraftApp, Tool};
use craft::menu::{LANGUAGE_COMMAND, Row, THEME_COMMAND};
use photocraft_engine::prefs::DEFAULT_TOOLBAR;

impl PhotocraftApp {
    pub fn bind_page(&mut self, save: impl FnMut() + 'static) {
        self.services.host_save = Some(Box::new(save));
        self.session.type_overflow_visible = true;
        self.session.edit_prefs(|prefs| {
            prefs.performance.memory_usage_mb = 256;
            prefs.type_.enable_glyph_alternates = true;
            let toolbar = &mut prefs.toolbar;
            toolbar.show_more = false;
            toolbar.show_screen_mode = false;
            for name in DEFAULT_TOOLBAR.iter().flat_map(|slot| slot.iter().copied()) {
                if Tool::from_name(name).is_some_and(|tool| !page_tool(tool)) && !toolbar.hidden.iter().any(|n| n == name) {
                    toolbar.hidden.push(name.to_string());
                }
            }
        });
    }

    pub(crate) fn hosted(&self) -> bool {
        self.services.host_save.is_some()
    }

    pub(crate) fn allows_tool(&self, tool: Tool) -> bool {
        !self.hosted() || page_tool(tool)
    }

    pub(crate) fn check_page_command(&self, id: &str, params: &serde_json::Value) -> Result<(), String> {
        if self.hosted() && (host_manages(id) || id == "layer.duplicate" && params.get("document").is_some()) {
            return Err("页面由 Saber 管理，请使用页面工具栏。调整内容请使用图层变换。".into());
        }
        Ok(())
    }
}

/// Page dimensions and chapter navigation belong to the host; analysis tools are not part of page editing.
fn page_tool(tool: Tool) -> bool {
    !matches!(
        tool,
        Tool::Artboard | Tool::Crop | Tool::PerspectiveCrop | Tool::Slice | Tool::SliceSelect | Tool::ColorSampler | Tool::Ruler | Tool::Note | Tool::Count
    )
}

pub(crate) fn host_manages(id: &str) -> bool {
    (id.starts_with("file.") && !matches!(id, "file.save" | "file.placeEmbedded" | "file.export.exportAs" | "file.export.quickExportAsPng"))
        || crate::tool_shortcuts::tool(id).is_some_and(|tool| !page_tool(tool))
        || id.starts_with("image.imageRotation.")
        || id.starts_with("image.mode.")
        || id.starts_with("image.variables.")
        || id.starts_with("image.analysis.")
        || id.starts_with("edit.preferences.")
        || id.starts_with("edit.purge.")
        || id.starts_with("window.arrange.")
        || id.starts_with("window.document.")
        || id.starts_with("window.workspace.")
        || (id.starts_with("workspace.") && id != "workspace.reset")
        || id.starts_with("view.screenMode.")
        || id.starts_with("view.proofSetup")
        || id.starts_with("view.pixelAspectRatio")
        || id.starts_with("layer.videoLayers.")
        || id.starts_with("timeline.")
        || id.starts_with("plugin.")
        || id.starts_with("help.")
        || matches!(id, "window.home" | THEME_COMMAND | LANGUAGE_COMMAND | photocraft_engine::prefs::save_formats::COMMAND)
        || id.contains("artboard")
        || id.contains("Artboard")
        || matches!(
            id,
            "image.imageSize"
                | "image.canvasSize"
                | "image.crop"
                | "image.trim"
                | "image.revealAll"
                | "image.rotation.arbitrary"
                | "image.duplicate"
                | "image.applyDataSet"
                | "image.trap"
                | "layer.newLayerBasedSlice"
                | "layer.rasterize.video"
                | "filter.video.deInterlace"
                | "filter.video.ntscColors"
                | "layer.copyToDocument"
                | "layer.smartObjects.editContents"
                | "layer.smartObjects.convertToLinked"
                | "layer.smartObjects.relinkToFile"
                | "window.newWindowForDocument"
                | "window.nextDocument"
                | "window.previousDocument"
                | "window.panel.timeline"
                | "window.panel.actions"
                | "window.panel.measurementLog"
                | "window.panel.notes"
                | "window.panel.modifierKeys"
                | "edit.keyboardShortcuts"
                | "edit.menus"
                | "edit.toolbar"
                | "edit.colorSettings"
                | "edit.assignProfile"
                | "edit.convertToProfile"
                | "edit.contentAwareFill"
                | "type.loadDefaultTypeStyles"
                | "type.saveDefaultTypeStyles"
                | "view.proofColors"
                | "view.gamutWarning"
                | "view.printSize"
                | "view.thirtyTwoBitPreviewOptions"
                | "view.show.slices"
                | "view.show.notes"
                | "view.snapTo.slices"
                | "view.lockSlices"
                | "view.clearSlices"
        )
}

pub(crate) fn page_rows(items: &mut Vec<Row>) {
    items.retain(|item| item.label == "---" || (!host_manages(&item.command.id) && crate::menus::is_live(&item.command.id)));
    for item in items.iter_mut() {
        match item.command.id.as_str() {
            "file.save" => item.label = tl!("Save Current Page").into(),
            "file.placeEmbedded" => item.label = tl!("Place Image…").into(),
            "file.export.exportAs" => item.label = tl!("Export Image…").into(),
            "workspace.reset" => {
                item.label = tl!("Reset Panels").into();
                item.path = vec!["Window".into()];
            }
            _ => {}
        }
        if item.command.id.starts_with("file.export.") {
            item.path = vec!["File".into()];
        }
    }
    let paths: Vec<_> = items.iter().filter(|item| item.label != "---").map(|item| item.path.clone()).collect();
    items.retain(|item| item.label != "---" || paths.iter().any(|path| path.starts_with(&item.path)));
}
