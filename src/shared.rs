// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! What the threads of a program may share: a value made once, and a value that one of them changes
//! at a time. Without the standard library there is one thread, and nothing waits.

/// A value with several owners. Their count needs atomic exchanges, which the smallest microcontrollers do
/// not have: there, one thread runs, and a plain count serves under the same name.
#[cfg(target_has_atomic = "ptr")]
pub(crate) use alloc::sync::{Arc, Weak};

#[cfg(not(target_has_atomic = "ptr"))]
pub(crate) use alloc::rc::{Rc as Arc, Weak};

/// A value made when it is first asked for, and kept.
#[cfg(feature = "std")]
pub(crate) use std::sync::OnceLock as MadeOnce;

#[cfg(not(feature = "std"))]
pub(crate) use core::cell::OnceCell as MadeOnce;

#[cfg(all(feature = "compress", feature = "std"))]
pub(crate) use lock::Signal;
/// Compressors alone change a value that others may be reading: the kept indexes of a dictionary, the
/// far matches of a frame, the tasks of its jobs.
#[cfg(feature = "compress")]
pub(crate) use lock::{Held, Lock};

#[cfg(all(feature = "compress", feature = "std"))]
mod lock {
    use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

    /// A value changed by who holds it. No code panics while it leaves the value half changed: a lock
    /// that a panic left behind holds a whole one, and is held like any other.
    pub(crate) struct Lock<Value>(Mutex<Value>);

    /// The value, for as long as it is held.
    pub(crate) type Held<'lock, Value> = MutexGuard<'lock, Value>;

    impl<Value> Lock<Value> {
        pub(crate) fn new(value: Value) -> Lock<Value> {
            Lock(Mutex::new(value))
        }

        pub(crate) fn hold(&self) -> Held<'_, Value> {
            self.0.lock().unwrap_or_else(PoisonError::into_inner)
        }
    }

    /// Wakes the threads that wait for a change of a value.
    pub(crate) struct Signal(Condvar);

    impl Signal {
        pub(crate) fn new() -> Signal {
            Signal(Condvar::new())
        }

        /// Lets go of the value until the next change, then holds it again. The change may not be the
        /// one waited for: the caller looks, and waits again.
        pub(crate) fn wait<'lock, Value>(&self, held: Held<'lock, Value>) -> Held<'lock, Value> {
            self.0.wait(held).unwrap_or_else(PoisonError::into_inner)
        }

        pub(crate) fn wake_one(&self) {
            self.0.notify_one();
        }

        pub(crate) fn wake_all(&self) {
            self.0.notify_all();
        }
    }
}

#[cfg(all(feature = "compress", not(feature = "std")))]
mod lock {
    use core::cell::{RefCell, RefMut};

    /// A value changed by who holds it. The one thread there is never holds it twice.
    pub(crate) struct Lock<Value>(RefCell<Value>);

    /// The value, for as long as it is held.
    pub(crate) type Held<'lock, Value> = RefMut<'lock, Value>;

    impl<Value> Lock<Value> {
        pub(crate) fn new(value: Value) -> Lock<Value> {
            Lock(RefCell::new(value))
        }

        pub(crate) fn hold(&self) -> Held<'_, Value> {
            self.0.borrow_mut()
        }
    }
}
