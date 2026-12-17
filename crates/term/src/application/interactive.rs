//! Exclusive terminal handoff for command argument expansion.

use super::App;
use crate::job::InteractiveShellRequest;
use futures_util::StreamExt;

impl<B: tui::backend::Backend + tui::backend::BackendExt> App<B>
where
    B::Error: std::error::Error + Send + Sync + 'static,
{
    pub(super) async fn interactive_shell(
        &mut self,
        request: InteractiveShellRequest,
    ) -> anyhow::Result<bool> {
        if request.result.is_closed() {
            return Ok(true);
        }
        let Some(input) = self.terminal_input.as_ref() else {
            drop(request.command);
            let _ = request.result.send(Err(anyhow::anyhow!(
                "interactive shell expansion requires a real terminal"
            )));
            return Ok(true);
        };
        {
            let mut request = request;
            let paused = input.pause();
            // Install before releasing raw mode and retain through reclamation:
            // console Ctrl-c is also delivered to Mitos while the child runs.
            #[cfg(windows)]
            let _control = match process::ControlHandler::install() {
                Ok(control) => control,
                Err(error) => {
                    let _ = request.result.send(Err(error.into()));
                    return Ok(true);
                }
            };
            let mut signal = None;
            let output = match self.restore_term() {
                Ok(()) => {
                    // Do not process editor input, callbacks or renders until the
                    // child has returned terminal ownership. Dropping execution
                    // cleans up its processes and restores console ownership.
                    tokio::select! {
                        result = process::run(request.command) => result,
                        _ = request.result.closed() => Err(anyhow::anyhow!("Command cancelled")),
                        Some(received) = self.signals.next() => {
                            signal = Some(received);
                            Err(anyhow::anyhow!("Interactive shell interrupted"))
                        }
                    }
                }
                Err(error) => Err(error.into()),
            };
            // Always reclaim modes and input, including spawn failure and cancellation.
            let claimed = self.terminal.backend_mut().claim();
            drop(paused);
            claimed?;
            let area = view::graphics::Rect::from(self.terminal.size()?);
            self.compositor.resize(area);
            self.compositor.need_full_redraw();
            let _ = request.result.send(output);
            if let Some(signal) = signal {
                return Ok(self.handle_signals(signal).await);
            }
            self.checkpoint_program_resume(true);
            self.request_frame();
            Ok(true)
        }
    }
}

#[cfg(windows)]
#[path = "interactive/windows.rs"]
mod process;

#[cfg(unix)]
pub use process::run_interactive_shell;

#[cfg(not(windows))]
mod process {
    use anyhow::{ensure, Context};
    use futures_util::StreamExt;
    use std::{fs::File, io, os::fd::AsRawFd, process::Stdio};

    /// Changing the foreground group from the background would otherwise stop
    /// the editor with SIGTTOU. Block it only on this thread, for this syscall.
    fn foreground(fd: libc::c_int, group: libc::pid_t) -> io::Result<()> {
        unsafe {
            let mut mask = std::mem::zeroed();
            let mut previous = std::mem::zeroed();
            libc::sigemptyset(&mut mask);
            libc::sigaddset(&mut mask, libc::SIGTTOU);
            let error = libc::pthread_sigmask(libc::SIG_BLOCK, &mask, &mut previous);
            if error != 0 {
                return Err(io::Error::from_raw_os_error(error));
            }
            let result = libc::tcsetpgrp(fd, group);
            let error = io::Error::last_os_error();
            libc::pthread_sigmask(libc::SIG_SETMASK, &previous, std::ptr::null_mut());
            if result == -1 {
                return Err(error);
            }
        }
        Ok(())
    }

    struct Terminal {
        tty: File,
        group: libc::pid_t,
    }

    impl Drop for Terminal {
        fn drop(&mut self) {
            if let Err(error) = foreground(self.tty.as_raw_fd(), self.group) {
                log::error!("Could not restore terminal foreground process group: {error}");
            }
        }
    }

    struct ProcessGroup(libc::pid_t);

    impl Drop for ProcessGroup {
        fn drop(&mut self) {
            // A shell may have spawned pipelines or a TUI grandchild. Killing
            // just the shell would leave those children attached to our terminal.
            unsafe { libc::kill(-self.0, libc::SIGKILL) };
        }
    }

    pub(super) async fn run(
        command: tokio::process::Command,
    ) -> anyhow::Result<std::process::Output> {
        run_interactive_shell(command, usize::MAX).await
    }

    /// Give a shell the caller's controlling terminal for stdin and stderr.
    /// Reserve stdout for expansion, failing rather than returning a partial
    /// result above `limit` bytes. Drop the future to cancel the process group.
    pub async fn run_interactive_shell(
        mut command: tokio::process::Command,
        limit: usize,
    ) -> anyhow::Result<std::process::Output> {
        use std::os::unix::process::CommandExt;

        let tty = File::options()
            .read(true)
            .write(true)
            .open("/dev/tty")
            .context("Could not open the controlling terminal")?;
        let fd = tty.as_raw_fd();
        let group = unsafe { libc::tcgetpgrp(fd) };
        ensure!(
            group >= 0,
            "Could not read terminal foreground process group: {}",
            io::Error::last_os_error()
        );
        let terminal = Terminal { tty, group };
        command
            .stdin(terminal.tty.try_clone()?)
            .stderr(terminal.tty.try_clone()?)
            .stdout(Stdio::piped())
            .kill_on_drop(true);
        command.as_std_mut().process_group(0);
        // The child claims the foreground before exec, avoiding a race in which
        // its first terminal read receives SIGTTIN. This closure uses only
        // async-signal-safe syscalls, with no allocation or locks.
        unsafe {
            command.pre_exec(move || foreground(fd, libc::getpid()));
        }
        let mut child_signals = signal_hook_tokio::Signals::new([libc::SIGCHLD])?;
        let mut child = command
            .spawn()
            .context("Could not start interactive shell")?;
        let group = ProcessGroup(child.id().expect("spawned child has an id") as libc::pid_t);
        let stdout = child.stdout.take().expect("piped interactive shell stdout");
        let output = async {
            let (status, stdout) = tokio::try_join!(
                async { Ok::<_, anyhow::Error>(child.wait().await?) },
                read_stdout(stdout, limit),
            )?;
            Ok::<_, anyhow::Error>(std::process::Output {
                status,
                stdout,
                stderr: Vec::new(),
            })
        };
        tokio::pin!(output);
        let result = loop {
            tokio::select! {
                output = &mut output => break output,
                _ = child_signals.next() => {
                    // We have no suspended-job UI. Recover the terminal instead
                    // of waiting forever if the child is stopped (e.g. Ctrl-z).
                    let mut info = unsafe { std::mem::zeroed::<libc::siginfo_t>() };
                    let status = unsafe {
                        libc::waitid(libc::P_PID, group.0 as _, &mut info,
                            libc::WSTOPPED | libc::WNOHANG | libc::WNOWAIT)
                    };
                    if status == 0 && unsafe { info.si_pid() } != 0 {
                        anyhow::bail!("Interactive shell was suspended");
                    }
                }
            }
        };
        drop(group);
        drop(terminal);
        result
    }

    async fn read_stdout(
        stdout: impl tokio::io::AsyncRead,
        limit: usize,
    ) -> anyhow::Result<Vec<u8>> {
        use tokio::io::AsyncReadExt;
        let mut bytes = Vec::new();
        let reader = stdout.take((limit as u64).saturating_add(1));
        tokio::pin!(reader);
        reader.read_to_end(&mut bytes).await?;
        ensure!(
            bytes.len() <= limit,
            "Interactive shell output exceeds {limit} bytes"
        );
        Ok(bytes)
    }

    #[cfg(test)]
    #[tokio::test]
    async fn rejects_overflow_without_waiting_for_eof() {
        use tokio::io::AsyncWriteExt;
        let (mut writer, reader) = tokio::io::duplex(8);
        writer.write_all(b"abcde").await.unwrap();
        let result =
            tokio::time::timeout(std::time::Duration::from_secs(1), read_stdout(reader, 4))
                .await
                .unwrap();
        assert!(result.is_err());
        assert_eq!(read_stdout(&b"a\0\r\n"[..], 4).await.unwrap(), b"a\0\r\n");
    }
}
