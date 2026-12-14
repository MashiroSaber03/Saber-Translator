//! Paint inspection shared by unit and integration UI tests.

/// Every text shape drawn this frame, including nested lists and retained paint chunks.
pub(crate) fn drawn_text<State>(h: &egui_kittest::Harness<'_, State>) -> Vec<String> {
    fn collect(shape: &egui::Shape, text: &mut Vec<String>) {
        match shape {
            egui::Shape::Text(shape) => text.push(shape.galley.job.text.clone()),
            egui::Shape::Vec(shapes) => shapes.iter().for_each(|shape| collect(shape, text)),
            egui::Shape::PaintChunk(shapes) => shapes.iter().for_each(|clipped| collect(&clipped.shape, text)),
            _ => {}
        }
    }
    let mut text = Vec::new();
    for clipped in &h.output().shapes {
        collect(&clipped.shape, &mut text);
    }
    text
}
