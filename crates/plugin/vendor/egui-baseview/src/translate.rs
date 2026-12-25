use keyboard_types::Modifiers;

/// The egui modifiers for the keyboard modifiers a host reports. On macOS the Command key is
/// `META`, and egui's `command` and `mac_cmd` follow it; `ctrl` is the Control key. Elsewhere
/// `command` is Control, as egui expects.
pub(crate) fn egui_modifiers(m: Modifiers) -> egui::Modifiers {
    egui_modifiers_for(m, cfg!(target_os = "macos"))
}

fn egui_modifiers_for(m: Modifiers, mac: bool) -> egui::Modifiers {
    let ctrl = m.contains(Modifiers::CONTROL);
    let mac_cmd = mac && m.contains(Modifiers::META);
    egui::Modifiers {
        alt: m.contains(Modifiers::ALT),
        shift: m.contains(Modifiers::SHIFT),
        ctrl,
        mac_cmd,
        command: if mac { mac_cmd } else { ctrl },
    }
}

pub(crate) fn translate_mouse_button(button: baseview::MouseButton) -> Option<egui::PointerButton> {
    match button {
        baseview::MouseButton::Left => Some(egui::PointerButton::Primary),
        baseview::MouseButton::Right => Some(egui::PointerButton::Secondary),
        baseview::MouseButton::Middle => Some(egui::PointerButton::Middle),
        _ => None,
    }
}

pub(crate) fn translate_virtual_key(key: &keyboard_types::Key) -> Option<egui::Key> {
    use egui::Key;
    use keyboard_types::Key as K;

    Some(match key {
        K::ArrowDown => Key::ArrowDown,
        K::ArrowLeft => Key::ArrowLeft,
        K::ArrowRight => Key::ArrowRight,
        K::ArrowUp => Key::ArrowUp,

        K::Escape => Key::Escape,
        K::Tab => Key::Tab,
        K::Backspace => Key::Backspace,
        K::Enter => Key::Enter,

        K::Insert => Key::Insert,
        K::Delete => Key::Delete,
        K::Home => Key::Home,
        K::End => Key::End,
        K::PageUp => Key::PageUp,
        K::PageDown => Key::PageDown,

        K::Character(s) => match s.chars().next()?.to_ascii_lowercase() {
            ' ' => Key::Space,
            '-' => Key::Minus,
            '+' => Key::Plus,
            '=' => Key::Equals,
            '.' => Key::Period,
            ',' => Key::Comma,
            '/' => Key::Slash,
            ';' => Key::Semicolon,
            ':' => Key::Colon,
            '0' => Key::Num0,
            '1' => Key::Num1,
            '2' => Key::Num2,
            '3' => Key::Num3,
            '4' => Key::Num4,
            '5' => Key::Num5,
            '6' => Key::Num6,
            '7' => Key::Num7,
            '8' => Key::Num8,
            '9' => Key::Num9,
            'a' => Key::A,
            'b' => Key::B,
            'c' => Key::C,
            'd' => Key::D,
            'e' => Key::E,
            'f' => Key::F,
            'g' => Key::G,
            'h' => Key::H,
            'i' => Key::I,
            'j' => Key::J,
            'k' => Key::K,
            'l' => Key::L,
            'm' => Key::M,
            'n' => Key::N,
            'o' => Key::O,
            'p' => Key::P,
            'q' => Key::Q,
            'r' => Key::R,
            's' => Key::S,
            't' => Key::T,
            'u' => Key::U,
            'v' => Key::V,
            'w' => Key::W,
            'x' => Key::X,
            'y' => Key::Y,
            'z' => Key::Z,
            _ => {
                return None;
            }
        },
        _ => {
            return None;
        }
    })
}

pub(crate) fn translate_cursor_icon(cursor: egui::CursorIcon) -> baseview::MouseCursor {
    match cursor {
        egui::CursorIcon::Default => baseview::MouseCursor::Default,
        egui::CursorIcon::None => baseview::MouseCursor::Hidden,
        egui::CursorIcon::ContextMenu => baseview::MouseCursor::Hand,
        egui::CursorIcon::Help => baseview::MouseCursor::Help,
        egui::CursorIcon::PointingHand => baseview::MouseCursor::Hand,
        egui::CursorIcon::Progress => baseview::MouseCursor::PtrWorking,
        egui::CursorIcon::Wait => baseview::MouseCursor::Working,
        egui::CursorIcon::Cell => baseview::MouseCursor::Cell,
        egui::CursorIcon::Crosshair => baseview::MouseCursor::Crosshair,
        egui::CursorIcon::Text => baseview::MouseCursor::Text,
        egui::CursorIcon::VerticalText => baseview::MouseCursor::VerticalText,
        egui::CursorIcon::Alias => baseview::MouseCursor::Alias,
        egui::CursorIcon::Copy => baseview::MouseCursor::Copy,
        egui::CursorIcon::Move => baseview::MouseCursor::Move,
        egui::CursorIcon::NoDrop => baseview::MouseCursor::NotAllowed,
        egui::CursorIcon::NotAllowed => baseview::MouseCursor::NotAllowed,
        egui::CursorIcon::Grab => baseview::MouseCursor::Hand,
        egui::CursorIcon::Grabbing => baseview::MouseCursor::HandGrabbing,
        egui::CursorIcon::AllScroll => baseview::MouseCursor::AllScroll,
        egui::CursorIcon::ResizeHorizontal => baseview::MouseCursor::EwResize,
        egui::CursorIcon::ResizeNeSw => baseview::MouseCursor::NeswResize,
        egui::CursorIcon::ResizeNwSe => baseview::MouseCursor::NwseResize,
        egui::CursorIcon::ResizeVertical => baseview::MouseCursor::NsResize,
        egui::CursorIcon::ResizeEast => baseview::MouseCursor::EResize,
        egui::CursorIcon::ResizeSouthEast => baseview::MouseCursor::SeResize,
        egui::CursorIcon::ResizeSouth => baseview::MouseCursor::SResize,
        egui::CursorIcon::ResizeSouthWest => baseview::MouseCursor::SwResize,
        egui::CursorIcon::ResizeWest => baseview::MouseCursor::WResize,
        egui::CursorIcon::ResizeNorthWest => baseview::MouseCursor::NwResize,
        egui::CursorIcon::ResizeNorth => baseview::MouseCursor::NResize,
        egui::CursorIcon::ResizeNorthEast => baseview::MouseCursor::NeResize,
        egui::CursorIcon::ResizeColumn => baseview::MouseCursor::ColResize,
        egui::CursorIcon::ResizeRow => baseview::MouseCursor::RowResize,
        egui::CursorIcon::ZoomIn => baseview::MouseCursor::ZoomIn,
        egui::CursorIcon::ZoomOut => baseview::MouseCursor::ZoomOut,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keyboard_types::Key as K;

    #[test]
    fn typed_characters_map_to_egui_keys_including_punctuation() {
        assert_eq!(translate_virtual_key(&K::Character("A".into())), Some(egui::Key::A));
        assert_eq!(translate_virtual_key(&K::Character("-".into())), Some(egui::Key::Minus));
        assert_eq!(translate_virtual_key(&K::Character(".".into())), Some(egui::Key::Period));
    }

    #[test]
    fn command_is_the_meta_key_on_mac_and_control_elsewhere() {
        let mac = egui_modifiers_for(Modifiers::META | Modifiers::CONTROL, true);
        assert!(mac.mac_cmd && mac.command && mac.ctrl);

        let mac_ctrl_only = egui_modifiers_for(Modifiers::CONTROL, true);
        assert!(!mac_ctrl_only.mac_cmd && !mac_ctrl_only.command && mac_ctrl_only.ctrl);

        let other = egui_modifiers_for(Modifiers::CONTROL, false);
        assert!(other.command && other.ctrl && !other.mac_cmd);

        let other_meta_only = egui_modifiers_for(Modifiers::META, false);
        assert!(!other_meta_only.command && !other_meta_only.ctrl && !other_meta_only.mac_cmd);
    }
}
