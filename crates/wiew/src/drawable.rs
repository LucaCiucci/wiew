use std::{rc::Rc, sync::Arc};

use crate::{Pass, WCx};

/// An object that can be drawn into a render pass.
pub trait Drawable {
    /// Draw the component into an active render pass.
    ///
    /// All GPU resources are obtained from `cx.resources` (via the
    /// managed wrappers), so the same component works across different
    /// [`WCx`] contexts.
    fn draw(&self, cx: &mut WCx, pass: &mut Pass);
}

impl<T: Drawable + ?Sized> Drawable for Box<T> {
    fn draw(&self, cx: &mut WCx, pass: &mut Pass) {
        (&**self).draw(cx, pass);
    }
}

impl<T: Drawable + ?Sized> Drawable for Arc<T> {
    fn draw(&self, cx: &mut WCx, pass: &mut Pass) {
        (&**self).draw(cx, pass);
    }
}

impl<T: Drawable + ?Sized> Drawable for Rc<T> {
    fn draw(&self, cx: &mut WCx, pass: &mut Pass) {
        (&**self).draw(cx, pass);
    }
}

impl<T: Drawable> Drawable for Vec<T> {
    fn draw(&self, cx: &mut WCx, pass: &mut Pass) {
        for x in self {
            x.draw(cx, pass);
        }
    }
}
