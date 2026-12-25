//! Scheduling class and idle-sleep timing of the engine's threads.
//!
//! On macOS a normal-priority thread can be moved to the efficiency cores or starved by a busy
//! DAW, and then the worker falls behind the 44.1 kHz clock. `pthread_set_qos_class_self_np` puts
//! the calling thread in the user-interactive class, the class that Core Audio's own threads use.
//!
//! On Windows normal-priority worker threads are preempted by background services (such as
//! Defender or Search Indexer) and by our own JIT compile threads, and `std::thread::sleep` is
//! quantised to the default 15.625 ms system timer tick. `SetThreadPriority` keeps the worker
//! above background tasks while staying below `THREAD_PRIORITY_TIME_CRITICAL` audio callbacks,
//! and [`IdleSleeper`] pairs a 1 ms timer period with a high-resolution waitable timer so
//! sub-millisecond worker sleeps do not drain a low-latency ring buffer.

use std::time::Duration;

/// `QOS_CLASS_USER_INTERACTIVE` from `<sys/qos.h>`.
pub const USER_INTERACTIVE: u32 = 0x21;
/// `QOS_CLASS_USER_INITIATED` from `<sys/qos.h>`: below the host's audio threads, above utility.
pub const USER_INITIATED: u32 = 0x19;
/// `QOS_CLASS_UTILITY` from `<sys/qos.h>`. Long-running work the host does not wait on. Unlike
/// `QOS_CLASS_BACKGROUND` it is not I/O-throttled, so a state delta still finishes inside the
/// save's timeout.
pub const UTILITY: u32 = 0x11;

/// Put the calling thread in the user-interactive `QoS` class. Returns `false` if the platform has no
/// such class or the system refused it. Never blocks and does not allocate.
#[must_use]
pub fn set_user_interactive() -> bool {
    set_class(USER_INTERACTIVE)
}

/// Put the calling thread in the user-initiated `QoS` class: high enough to stay on performance
/// cores, low enough that the host's audio threads always win. Returns `false` if the platform has
/// no such class or the system refused it.
#[must_use]
pub fn set_user_initiated() -> bool {
    set_class(USER_INITIATED)
}

/// Put the calling thread in the utility `QoS` class, so it never competes with the audio threads.
/// Returns `false` if the platform has no such class or the system refused it.
#[must_use]
pub fn set_utility() -> bool {
    set_class(UTILITY)
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code, reason = "the engine's platform scheduling FFI: a documented libSystem call")]
fn set_class(class: u32) -> bool {
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    // SAFETY: the call takes a plain QoS class constant and a priority offset (0). It only changes
    // the scheduling class of the calling thread and reads no memory of ours.
    unsafe { pthread_set_qos_class_self_np(class, 0) == 0 }
}

#[cfg(windows)]
#[allow(unsafe_code, reason = "the engine's platform scheduling FFI: documented Win32 kernel32 calls")]
fn set_class(class: u32) -> bool {
    /// `THREAD_PRIORITY_HIGHEST`: above normal/background tasks, below `TIME_CRITICAL` audio callbacks.
    const THREAD_PRIORITY_HIGHEST: i32 = 2;
    /// `THREAD_PRIORITY_ABOVE_NORMAL`.
    const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
    /// `THREAD_PRIORITY_BELOW_NORMAL`: keeps helper threads out of the worker's way without I/O throttling.
    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadPriority(h_thread: isize, n_priority: i32) -> i32;
    }
    let priority = match class {
        USER_INTERACTIVE => THREAD_PRIORITY_HIGHEST,
        USER_INITIATED => THREAD_PRIORITY_ABOVE_NORMAL,
        _ => THREAD_PRIORITY_BELOW_NORMAL,
    };
    // SAFETY: `GetCurrentThread` returns a pseudo-handle valid for the calling thread, and
    // `SetThreadPriority` only adjusts the calling thread's priority with a valid Win32 constant.
    unsafe { SetThreadPriority(GetCurrentThread(), priority) != 0 }
}

#[cfg(not(any(target_os = "macos", windows)))]
fn set_class(_class: u32) -> bool {
    false
}

/// Sleeps for short worker-idle intervals without waking late on coarse system timer ticks.
///
/// On Windows this requests a 1 ms multimedia timer period for its lifetime and sleeps on a
/// reusable `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` waitable timer (falling back to
/// `std::thread::sleep` if the OS refuses to create or arm the timer). Elsewhere it delegates
/// directly to `std::thread::sleep`.
#[cfg(windows)]
pub(crate) struct IdleSleeper {
    timer: isize,
    period_set: bool,
}

#[cfg(windows)]
#[allow(unsafe_code, reason = "Windows high-resolution waitable timer and multimedia timer period FFI")]
impl IdleSleeper {
    const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
    /// `SYNCHRONIZE | TIMER_MODIFY_STATE`.
    const TIMER_ACCESS: u32 = 0x0010_0002;
    const INFINITE: u32 = 0xFFFF_FFFF;

    pub(crate) fn new() -> Self {
        #[link(name = "winmm")]
        unsafe extern "system" {
            fn timeBeginPeriod(u_period: u32) -> u32;
        }
        unsafe extern "system" {
            fn CreateWaitableTimerExW(
                lp_timer_attributes: *const std::ffi::c_void,
                lp_timer_name: *const u16,
                dw_flags: u32,
                dw_desired_access: u32,
            ) -> isize;
        }
        // SAFETY: `timeBeginPeriod(1)` requests 1 ms timer resolution for this process and is paired
        // with `timeEndPeriod(1)` in `Drop` only when it returns `TIMERR_NOERROR` (0).
        let period_set = unsafe { timeBeginPeriod(1) == 0 };
        // SAFETY: creates an unnamed private waitable timer owned by `self` and closed in `Drop`.
        let timer = unsafe {
            CreateWaitableTimerExW(
                std::ptr::null(),
                std::ptr::null(),
                Self::CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                Self::TIMER_ACCESS,
            )
        };
        Self { timer, period_set }
    }

    pub(crate) fn sleep(&self, dur: Duration) {
        if dur.is_zero() {
            return;
        }
        if self.timer != 0 {
            unsafe extern "system" {
                fn SetWaitableTimerEx(
                    h_timer: isize,
                    lp_due_time: *const i64,
                    l_period: i32,
                    pfn_completion_routine: *const std::ffi::c_void,
                    lp_arg_to_completion_routine: *const std::ffi::c_void,
                    wake_context: *const std::ffi::c_void,
                    tolerable_delay: u32,
                ) -> i32;
                fn WaitForSingleObject(h_handle: isize, dw_milliseconds: u32) -> u32;
            }
            // Negative relative time in 100-nanosecond intervals (at least one tick).
            let ticks = i64::try_from(dur.as_nanos() / 100).unwrap_or(i64::MAX).max(1);
            let due = -ticks;
            // SAFETY: `self.timer` is a live handle created by `CreateWaitableTimerExW`, `due` is a
            // valid pointer for the call, and no completion routine or wake context is passed.
            let armed = unsafe {
                SetWaitableTimerEx(
                    self.timer,
                    &raw const due,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                ) != 0
            };
            if armed {
                // SAFETY: `self.timer` is a live waitable timer handle just armed above.
                unsafe {
                    let _ = WaitForSingleObject(self.timer, Self::INFINITE);
                }
                return;
            }
        }
        std::thread::sleep(dur);
    }
}

#[cfg(windows)]
#[allow(unsafe_code, reason = "closes the Win32 timer handle and balances timeBeginPeriod(1)")]
impl Drop for IdleSleeper {
    fn drop(&mut self) {
        if self.timer != 0 {
            unsafe extern "system" {
                fn CloseHandle(h_object: isize) -> i32;
            }
            // SAFETY: `self.timer` was returned by `CreateWaitableTimerExW` and is closed once here.
            unsafe {
                let _ = CloseHandle(self.timer);
            }
        }
        if self.period_set {
            #[link(name = "winmm")]
            unsafe extern "system" {
                fn timeEndPeriod(u_period: u32) -> u32;
            }
            // SAFETY: balances the successful `timeBeginPeriod(1)` call in `IdleSleeper::new`.
            unsafe {
                let _ = timeEndPeriod(1);
            }
        }
    }
}

/// Sleeps for short worker-idle intervals; delegates directly to `std::thread::sleep` off Windows.
#[cfg(not(windows))]
pub(crate) struct IdleSleeper;

#[cfg(not(windows))]
impl IdleSleeper {
    pub(crate) fn new() -> Self {
        Self
    }

    #[allow(clippy::unused_self, reason = "matches the Windows IdleSleeper method signature")]
    pub(crate) fn sleep(&self, dur: Duration) {
        std::thread::sleep(dur);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_sleeper_wakes_for_sub_millisecond_sleep() {
        let sleeper = IdleSleeper::new();
        sleeper.sleep(Duration::from_micros(500));
    }

    #[test]
    fn set_class_does_not_fail_on_supported_platforms() {
        let ok = set_utility();
        if cfg!(any(target_os = "macos", windows)) {
            assert!(ok, "expected thread priority call to succeed on macOS/Windows");
        }
    }
}
