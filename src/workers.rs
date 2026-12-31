// Copyright 2026 Mounir R'Quiba
// SPDX-License-Identifier: Apache-2.0

//! Tasks shared between threads, their results given back in the order of the tasks.
//!
//! A [`Board`] holds the tasks that wait and the results that nobody has collected. Threads take
//! the tasks in the order they were added ([`Board::work_until_closed`]); whoever added them
//! collects the results by their index, whatever the order they arrive in. A task that panics
//! gives an [`Outcome::Panicked`] and stops nothing else. A [`ThreadPool`] starts those threads as the tasks come, and
//! ends them.
//!
//! Without the standard library there is no thread but the calling one: it does the tasks itself,
//! in their order, and finds every result there.

#[cfg(feature = "std")]
use alloc::borrow::ToOwned;
#[cfg(feature = "std")]
use alloc::boxed::Box;
use alloc::collections::{BTreeMap, VecDeque};
#[cfg(feature = "std")]
use alloc::string::String;
use alloc::vec::Vec;
#[cfg(feature = "std")]
use core::any::Any;

#[cfg(feature = "std")]
use std::thread::{self, JoinHandle};

use crate::encode::{Compressor, FrameSettings};
#[cfg(feature = "std")]
use crate::shared::Signal;
use crate::shared::{Arc, Held, Lock};

/// Work that a thread does with the compressor it keeps.
pub(crate) trait Task {
    /// Does the work and writes its result to `output`, whose earlier bytes are of no use.
    fn run(&self, compressor: &mut Compressor, output: &mut Vec<u8>);

    /// The capacity that the output is given, at most.
    fn output_bytes(&self) -> usize;
}

/// What became of a task.
pub(crate) enum Outcome {
    Written(Vec<u8>),
    /// The task panicked: what it panicked with.
    #[cfg(feature = "std")]
    Panicked(Box<dyn Any + Send>),
}

impl Outcome {
    fn capacity(&self) -> usize {
        match self {
            Outcome::Written(output) => output.capacity(),
            #[cfg(feature = "std")]
            Outcome::Panicked(_) => 0,
        }
    }
}

/// A task that is over: what became of it, and the task itself, whose memory can serve again.
pub(crate) struct Finished<Work> {
    pub(crate) outcome: Outcome,
    pub(crate) task: Work,
}

pub(crate) struct Board<Work> {
    state: Lock<BoardState<Work>>,
    #[cfg(feature = "std")]
    task_added: Signal,
    #[cfg(feature = "std")]
    task_finished: Signal,
}

struct BoardState<Work> {
    waiting: VecDeque<(usize, Work)>,
    finished: BTreeMap<usize, Finished<Work>>,
    /// Buffers that earlier results came in.
    spare_outputs: Vec<Vec<u8>>,
    /// The capacity of the outputs that the threads are writing.
    running_output_bytes: usize,
    idle_threads: usize,
    /// No task comes any more.
    is_closed: bool,
}

/// A task a thread is at, with the buffer it writes to.
struct Running<Work> {
    index: usize,
    task: Work,
    output: Vec<u8>,
    /// The capacity counted for the output.
    output_bytes: usize,
}

impl<Work: Task> BoardState<Work> {
    /// Takes the first task that waits together with its output, so that a buffer is never
    /// counted both as spare and as the one of a task.
    fn take_first(&mut self) -> Option<Running<Work>> {
        let (index, task) = self.waiting.pop_front()?;
        let output = self.spare_outputs.pop().unwrap_or_default();
        let output_bytes = task.output_bytes().max(output.capacity());
        self.running_output_bytes += output_bytes;
        Some(Running {
            index,
            task,
            output,
            output_bytes,
        })
    }
}

impl<Work> Board<Work> {
    /// Lets the threads go once they have done the tasks that wait.
    pub(crate) fn close(&self) {
        self.state.hold().is_closed = true;
        #[cfg(feature = "std")]
        self.task_added.wake_all();
    }

    /// Lets the threads go once they have done the tasks they are at.
    pub(crate) fn abandon(&self) {
        self.state.hold().waiting.clear();
        self.close();
    }
}

impl<Work: Task> Board<Work> {
    pub(crate) fn new() -> Board<Work> {
        Board {
            state: Lock::new(BoardState {
                waiting: VecDeque::new(),
                finished: BTreeMap::new(),
                spare_outputs: Vec::new(),
                running_output_bytes: 0,
                idle_threads: 0,
                is_closed: false,
            }),
            #[cfg(feature = "std")]
            task_added: Signal::new(),
            #[cfg(feature = "std")]
            task_finished: Signal::new(),
        }
    }

    fn state(&self) -> Held<'_, BoardState<Work>> {
        self.state.hold()
    }

    /// Adds a task, whose result is collected under `index`. Returns whether every thread at
    /// work here is busy: the task waits for one of them.
    pub(crate) fn add(&self, index: usize, task: Work) -> bool {
        let mut state = self.state();
        state.waiting.push_back((index, task));
        let is_waiting = state.waiting.len() > state.idle_threads;
        drop(state);
        #[cfg(feature = "std")]
        self.task_added.wake_one();
        is_waiting
    }

    /// Does the tasks of the board, one after the other, until it is closed and empty.
    #[cfg(feature = "std")]
    pub(crate) fn work_until_closed(&self, compressor: &mut Compressor) {
        while let Some(running) = self.next_task() {
            self.run(running, compressor);
        }
    }

    /// Does the first task that waits; `false` when none does.
    pub(crate) fn work_once(&self, compressor: &mut Compressor) -> bool {
        let Some(running) = self.state().take_first() else {
            return false;
        };
        self.run(running, compressor);
        true
    }

    /// The first task that waits, once there is one; `None` once the board is closed.
    #[cfg(feature = "std")]
    fn next_task(&self) -> Option<Running<Work>> {
        let mut state = self.state();
        loop {
            if let Some(running) = state.take_first() {
                return Some(running);
            }
            if state.is_closed {
                return None;
            }
            state.idle_threads += 1;
            state = self.task_added.wait(state);
            state.idle_threads -= 1;
        }
    }

    fn run(&self, running: Running<Work>, compressor: &mut Compressor) {
        let Running {
            index,
            task,
            output,
            output_bytes,
        } = running;
        let outcome = outcome_of(&task, compressor, output);
        let mut state = self.state();
        state.running_output_bytes -= output_bytes;
        state.finished.insert(index, Finished { outcome, task });
        drop(state);
        #[cfg(feature = "std")]
        self.task_finished.wake_all();
    }

    /// The task of `index`, if it is over.
    pub(crate) fn collect(&self, index: usize) -> Option<Finished<Work>> {
        self.state().finished.remove(&index)
    }

    /// The task of `index`, once it is over: a thread must be at it, or about to take it.
    #[cfg(feature = "std")]
    pub(crate) fn wait_for(&self, index: usize) -> Finished<Work> {
        let mut state = self.state();
        loop {
            if let Some(finished) = state.finished.remove(&index) {
                return finished;
            }
            state = self.task_finished.wait(state);
        }
    }

    /// Gives back the buffer of a result, for a later one.
    pub(crate) fn reuse(&self, output: Vec<u8>) {
        self.state().spare_outputs.push(output);
    }

    /// The capacity of the outputs there are, each counted once: those being written, those not
    /// collected yet, and the spare ones. A task that waits has none.
    pub(crate) fn output_bytes(&self) -> usize {
        let state = self.state();
        let spare_bytes: usize = state.spare_outputs.iter().map(Vec::capacity).sum();
        let finished = state.finished.values();
        let finished_bytes: usize = finished.map(|finished| finished.outcome.capacity()).sum();
        state.running_output_bytes + finished_bytes + spare_bytes
    }
}

/// Whether to wait for a task that is not over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    Never,
    UntilFinished,
}

/// The threads of an encoder, kept from frame to frame and gone with it. Without the standard library
/// there is none, and each task is done as it comes.
pub(crate) struct ThreadPool<Work> {
    /// What the compressor of each thread writes with.
    pub(crate) settings: FrameSettings,
    pub(crate) board: Arc<Board<Work>>,
    #[cfg(feature = "std")]
    pub(crate) threads: Vec<JoinHandle<()>>,
}

impl<Work> ThreadPool<Work> {
    pub(crate) fn thread_count(&self) -> usize {
        #[cfg(feature = "std")]
        {
            self.threads.len()
        }
        #[cfg(not(feature = "std"))]
        {
            0
        }
    }
}

#[cfg(feature = "std")]
impl<Work: Task + Send + 'static> ThreadPool<Work> {
    /// Adds a task, and a thread if all are busy and there are fewer than `most_threads`. When
    /// the system gives no thread at all, the task is done here, with `compressor`.
    pub(crate) fn add(
        &mut self,
        index: usize,
        task: Work,
        most_threads: usize,
        compressor: &mut Compressor,
    ) {
        let is_waiting = self.board.add(index, task);
        if is_waiting && self.threads.len() < most_threads {
            let settings = self.settings;
            let board = Arc::clone(&self.board);
            let started = thread::Builder::new()
                .spawn(move || board.work_until_closed(&mut Compressor::with_settings(settings)));
            // Without it, the task waits for the threads there are.
            if let Ok(thread) = started {
                self.threads.push(thread);
            }
        }
        if self.threads.is_empty() {
            self.board.work_once(compressor);
        }
    }
}

impl<Work: Task> ThreadPool<Work> {
    pub(crate) fn new(settings: FrameSettings) -> ThreadPool<Work> {
        ThreadPool {
            settings,
            board: Arc::new(Board::new()),
            #[cfg(feature = "std")]
            threads: Vec::new(),
        }
    }

    /// Does a task, with `compressor`.
    #[cfg(not(feature = "std"))]
    pub(crate) fn add(
        &mut self,
        index: usize,
        task: Work,
        _most_threads: usize,
        compressor: &mut Compressor,
    ) {
        self.board.add(index, task);
        self.board.work_once(compressor);
    }

    /// The task of `index`, if it is over, or once it is when `wait` says to wait.
    pub(crate) fn collect(&self, index: usize, wait: Wait) -> Option<Finished<Work>> {
        match wait {
            Wait::Never => self.board.collect(index),
            #[cfg(feature = "std")]
            Wait::UntilFinished => Some(self.board.wait_for(index)),
            // It was done as it came.
            #[cfg(not(feature = "std"))]
            Wait::UntilFinished => self.board.collect(index),
        }
    }
}

#[cfg(feature = "std")]
impl<Work> Drop for ThreadPool<Work> {
    fn drop(&mut self) {
        self.board.abandon();
        for thread in self.threads.drain(..) {
            // The board has caught whatever a task panicked with.
            drop(thread.join());
        }
    }
}

/// The text a thread panicked with.
#[cfg(feature = "std")]
pub(crate) fn panic_message(cause: &(dyn Any + Send)) -> String {
    if let Some(text) = cause.downcast_ref::<&str>() {
        return (*text).to_owned();
    }
    if let Some(text) = cause.downcast_ref::<String>() {
        return text.clone();
    }
    "no message".to_owned()
}

/// What `task` writes to `output`, or what it panicked with. A compressor that a panic left half way has
/// lent its tables, and starts with none.
#[cfg(feature = "std")]
fn outcome_of(task: &impl Task, compressor: &mut Compressor, mut output: Vec<u8>) -> Outcome {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let ran = catch_unwind(AssertUnwindSafe(|| task.run(compressor, &mut output)));
    match ran {
        Ok(()) => Outcome::Written(output),
        Err(cause) => Outcome::Panicked(cause),
    }
}

/// What `task` writes to `output`.
#[cfg(not(feature = "std"))]
fn outcome_of(task: &impl Task, compressor: &mut Compressor, mut output: Vec<u8>) -> Outcome {
    task.run(compressor, &mut output);
    Outcome::Written(output)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a failure is the test failure, with its location; a task that panics is what is tested"
)]
mod tests {
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use super::{Board, Outcome, Task};
    use crate::encode::{Compressor, EncoderOptions};

    const TASK_COUNT: usize = 40;
    /// More than the vector's own smallest capacity.
    const TEST_OUTPUT_BYTES: usize = 100;
    /// Far longer than the tasks take: only a thread that waits for ever gets there.
    const LONGEST_WAIT: Duration = Duration::from_secs(60);

    /// Writes its number, or panics with it.
    enum TestTask {
        Write(u8),
        Panic(u8),
    }

    impl Task for TestTask {
        fn run(&self, _compressor: &mut Compressor, output: &mut Vec<u8>) {
            output.clear();
            match self {
                TestTask::Write(number) => output.push(*number),
                TestTask::Panic(number) => panic!("task {number}"),
            }
        }

        fn output_bytes(&self) -> usize {
            TEST_OUTPUT_BYTES
        }
    }

    fn compressor() -> Compressor {
        Compressor::new(EncoderOptions::default())
    }

    /// What the task of `index` wrote, or the text it panicked with.
    fn result_of(board: &Board<TestTask>, index: usize) -> Result<Vec<u8>, String> {
        match board.wait_for(index).outcome {
            Outcome::Written(output) => Ok(output),
            Outcome::Panicked(cause) => Err(*cause.downcast::<String>().unwrap()),
        }
    }

    fn numbered(index: usize) -> u8 {
        u8::try_from(index).unwrap()
    }

    #[test]
    fn passing_results_are_collected_in_the_order_of_the_tasks() {
        let board = Board::new();
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| board.work_until_closed(&mut compressor()));
            }
            for index in 0..TASK_COUNT {
                board.add(index, TestTask::Write(numbered(index)));
            }
            for index in 0..TASK_COUNT {
                assert_eq!(result_of(&board, index), Ok(vec![numbered(index)]));
            }
            board.close();
        });
    }

    /// One task in four panics, on the two threads there are: each says so with its own text,
    /// and the others are done.
    #[test]
    fn breaking_a_task_that_panics_is_told_and_stops_no_other() {
        let board = Board::new();
        thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| board.work_until_closed(&mut compressor()));
            }
            for index in 0..TASK_COUNT {
                let number = numbered(index);
                let task = if index % 4 == 0 {
                    TestTask::Panic(number)
                } else {
                    TestTask::Write(number)
                };
                board.add(index, task);
            }
            for index in 0..TASK_COUNT {
                let expected = if index % 4 == 0 {
                    Err(format!("task {index}"))
                } else {
                    Ok(vec![numbered(index)])
                };
                assert_eq!(result_of(&board, index), expected);
            }
            board.close();
        });
    }

    /// Without any other thread, whoever added the tasks does them, in their order.
    #[test]
    fn neutral_the_calling_thread_alone_gives_the_same_results() {
        let board = Board::new();
        for index in 0..TASK_COUNT {
            assert!(board.add(index, TestTask::Write(numbered(index))));
        }
        assert!(board.collect(0).is_none());
        let mut compressor = compressor();
        let mut done_count = 0;
        while board.work_once(&mut compressor) {
            assert!(board.collect(done_count).is_some());
            done_count += 1;
        }
        assert_eq!(done_count, TASK_COUNT);
    }

    /// A closed board gives its last tasks, an abandoned one gives none; the threads leave both.
    #[test]
    fn inverse_threads_leave_a_board_that_is_closed_or_abandoned() {
        for is_abandoned in [false, true] {
            let board = std::sync::Arc::new(Board::new());
            board.add(0, TestTask::Write(7));
            if is_abandoned {
                board.abandon();
            } else {
                board.close();
            }
            let (left, has_left) = mpsc::channel();
            let worker_board = std::sync::Arc::clone(&board);
            thread::spawn(move || {
                worker_board.work_until_closed(&mut compressor());
                left.send(()).unwrap();
            });
            has_left.recv_timeout(LONGEST_WAIT).unwrap();
            assert_eq!(board.collect(0).is_some(), !is_abandoned);
        }
    }

    /// The buffer of a result serves a later one: no more are kept than were in use at once.
    #[test]
    fn derived_a_buffer_given_back_serves_again() {
        let board = Board::new();
        let mut compressor = compressor();
        for index in 0..TASK_COUNT {
            board.add(index, TestTask::Write(numbered(index)));
            board.work_once(&mut compressor);
            if let Outcome::Written(output) = board.wait_for(index).outcome {
                board.reuse(output);
            }
            assert_eq!(board.state().spare_outputs.len(), 1);
        }
    }

    /// From one state to the next, an output is counted once: not for a task that waits, then for
    /// the thread that writes it, for its result, and as a spare one that a later task takes.
    #[test]
    fn derived_an_output_is_counted_once_wherever_it_is() {
        let board = Board::new();
        for index in 0..3 {
            board.add(index, TestTask::Write(numbered(index)));
        }
        assert_eq!(board.output_bytes(), 0);
        let first = board.state().take_first().unwrap();
        assert_eq!(board.output_bytes(), TEST_OUTPUT_BYTES);
        board.run(first, &mut compressor());
        let written_bytes = board.output_bytes();
        let Outcome::Written(output) = board.wait_for(0).outcome else {
            unreachable!("the task writes");
        };
        assert_eq!(written_bytes, output.capacity());
        assert_eq!(board.output_bytes(), 0);
        let spare = Vec::with_capacity(3 * TEST_OUTPUT_BYTES);
        let spare_bytes = spare.capacity();
        board.reuse(spare);
        assert_eq!(board.output_bytes(), spare_bytes);
        let second = board.state().take_first().unwrap();
        assert_eq!(board.output_bytes(), spare_bytes);
        let third = board.state().take_first().unwrap();
        assert_eq!(board.output_bytes(), spare_bytes + TEST_OUTPUT_BYTES);
        board.run(second, &mut compressor());
        board.run(third, &mut compressor());
        assert_eq!(board.state().running_output_bytes, 0);
    }
}
