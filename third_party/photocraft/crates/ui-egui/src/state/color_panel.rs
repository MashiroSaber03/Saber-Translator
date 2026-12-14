use super::{Deserialize, Serialize};

/// Color panel state: the framework panel's settings. The Color Picker's Only Web Colors is the
/// framework picker memory's `web_colors`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ColorPanelState {
    /// What the panel shows, its ramp and which colour it edits (#6000).
    #[serde(flatten)]
    pub panel: craft::color_ui::ui::ColorPanelState,
}

impl ColorPanelState {
    /// The panel's settings as it shows them: with an alpha channel targeted, one K slider over the Grayscale Ramp,
    /// as in Photoshop (#17645); otherwise the stored ones. The stored mode and ramp stay, so the composite target
    /// shows them again.
    pub fn shown(&self, alpha_target: bool) -> craft::color_ui::ui::ColorPanelState {
        let mut shown = self.panel;
        if alpha_target {
            shown.mode = craft::color_ui::ui::ColorPanelMode::GrayscaleSlider;
            shown.ramp = craft::color_ui::ui::ColorPanelRamp::GrayscaleRamp;
        }
        shown
    }

    /// Takes the settings the panel reports while it shows [`Self::shown`]: with an alpha channel targeted the forced
    /// mode and ramp are not stored, every other setting is.
    pub fn take(&mut self, reported: craft::color_ui::ui::ColorPanelState, alpha_target: bool) {
        let (mode, ramp) = (self.panel.mode, self.panel.ramp);
        self.panel = reported;
        if alpha_target {
            self.panel.mode = mode;
            self.panel.ramp = ramp;
        }
    }
}
