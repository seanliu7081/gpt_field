#!/usr/bin/env python3
"""External, recordable caps for a single frozen Astranomy runner; stdlib only."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import signal
import time

POLL_S = 0.05
ACTION_BOUNDARY_GRACE_S = 0.2
CLEANUP_GRACE_S = 60.0
TERMINAL_EVENTS = {'user_stop', 'error'}
TERMINAL_PHASES = {'success', 'user_stop', 'infrastructure_error', 'simulator_terminated', 'diagnostic_complete'}


def write_json(path, value, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.watchdog-{os.getpid()}.tmp')
    try:
        with temporary.open('w') as file:
            json.dump(value, file, indent=2, sort_keys=True, allow_nan=False)
            file.write('\n')
        if exclusive:
            try:
                os.link(temporary, path)
            except FileExistsError:
                return False
        else:
            os.replace(temporary, path)
        return True
    finally:
        temporary.unlink(missing_ok=True)


def stable_json(path):
    """Read contents and the matching inode's mtime, including atomic replacement."""
    try:
        with path.open() as file:
            before = os.fstat(file.fileno())
            value = json.load(file)
            after = os.fstat(file.fileno())
        if (before.st_mtime_ns, before.st_size) != (after.st_mtime_ns, after.st_size):
            return None, None
        return value, after.st_mtime_ns / 1e9
    except (OSError, ValueError):
        return None, None


def process_identity(pid):
    try:
        raw = Path(f'/proc/{pid}/stat').read_text()
        tail = raw[raw.rindex(')') + 2:].split()
        return {'pid': pid, 'state': tail[0], 'pgid': int(tail[2]),
                'session_id': int(tail[3]), 'starttime': int(tail[19])}
    except (OSError, ValueError, IndexError):
        return None


class TraceTail:
    def __init__(self, path):
        self.path, self.inode, self.offset, self.partial = path, None, 0, b''
        self.terminal = None
        self.reset_seen_at = None   # monotonic time the runner's 'reset' event was first seen (its control_started)

    def refresh(self):
        try:
            with self.path.open('rb') as file:
                stat = os.fstat(file.fileno())
                inode = (stat.st_dev, stat.st_ino)
                if inode != self.inode or stat.st_size < self.offset:
                    self.inode, self.offset, self.partial = inode, 0, b''
                file.seek(self.offset)
                while True:
                    block = file.read(1024 * 1024)
                    if not block:
                        break
                    self.offset += len(block)
                    lines = (self.partial + block).split(b'\n')
                    self.partial = lines.pop()
                    for line in lines:
                        try:
                            event = json.loads(line)
                        except (ValueError, UnicodeError):
                            continue
                        if event.get('event') == 'reset' and self.reset_seen_at is None:
                            self.reset_seen_at = time.monotonic()
                        if event.get('event') in TERMINAL_EVENTS and self.terminal is None:
                            self.terminal = {key: event.get(key) for key in ('event', 'step', 'online_wall_s')}
        except OSError:
            pass
        return self.terminal


class Watchdog:
    def __init__(self, args):
        self.args = args
        self.run, self.helper = args.run.resolve(), args.helper.resolve()
        self.trial = self.run  # Astranomy writes directly at its run root.
        self.trace = TraceTail(self.trial / 'trace.jsonl')
        self.identity = None
        self.pidfd = None
        self.started = time.monotonic()
        self.launch_anchor = None
        self.launched_at_unix_s = None
        self.descendants = {}
        self.control_anchor = None
        self.anchor_evidence = None
        self.trigger = None
        self.trigger_monotonic = None
        self.signal_due = None
        self.signals = []
        self.terminal = None
        self.count = 0
        self.in_flight = False
        self.elapsed = None
        self.control_elapsed = None
        self.phase = 'waiting_for_runner'
        self.last_state_write = 0.0
        self.run_state = None
        self.done = False
        self.previous_state, _ = stable_json(self.helper / 'cap_watchdog_state.json')
        self.previous_trigger, _ = stable_json(self.helper / 'cap_trigger.json')
        if self.previous_trigger is None:
            self.previous_trigger, _ = stable_json(self.trial / 'operator_stop.request.json')

    def snapshot(self, status=None):
        return {'version': 'astranomy-external-caps-v2-control-time', 'status': status or self.phase,
                'runner': self.identity, 'attempted_model_calls': self.count,
                'model_request_in_flight': self.in_flight,
                'launch_elapsed_s': self.elapsed,
                'control_elapsed_s': self.control_elapsed,
                'max_control_seconds': self.args.max_control_seconds,
                'control_clock': 'from the trace reset event (runner control_started) minus run_state video_render_s',
                'max_calls': self.args.max_calls,
                'max_wall_seconds': self.args.max_wall_seconds,
                'call_comparison': 'strictly_greater_than', 'time_comparison': 'greater_than_or_equal', 'poll_seconds': POLL_S,
                'launch_anchor': self.anchor_evidence, 'tracked_descendants': list(self.descendants.values()), 'terminal_observed': self.terminal,
                'cap_trigger': self.trigger, 'signals': self.signals,
                'watchdog_elapsed_s': time.monotonic() - self.started,
                'updated_at_unix_s': time.time()}

    def publish(self, *, force=False):
        now = time.monotonic()
        if force or now - self.last_state_write >= 0.25:
            write_json(self.helper / 'cap_watchdog_state.json', self.snapshot())
            self.last_state_write = now

    def finish(self, outcome):
        self.done = True
        self.phase = outcome
        self.publish(force=True)
        write_json(self.helper / 'cap_watchdog_result.json', self.snapshot(outcome))

    def bind_runner(self):
        metadata, _ = stable_json(self.helper / 'process.json')
        if not isinstance(metadata, dict):
            return
        pid = metadata.get('pid')
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1 or pid == os.getpid():
            self.finish('invalid_runner_identity')
            return
        identity = process_identity(pid)
        if identity is None or identity['state'] in {'Z', 'X'}:
            self.finish('runner_exited_before_watch')
            return
        if metadata.get('starttime') not in (None, identity['starttime']):
            self.finish('runner_starttime_mismatch')
            return
        self.identity = identity
        launched = metadata.get('launched_monotonic')
        launched_wall = metadata.get('launched_at_unix_s')
        if (not isinstance(launched, (int, float)) or isinstance(launched, bool)
                or not math.isfinite(launched) or launched <= 0 or launched > time.monotonic()
                or not isinstance(launched_wall, (int, float)) or isinstance(launched_wall, bool)
                or not math.isfinite(launched_wall)):
            self.finish('invalid_launch_clock_metadata')
            return
        self.launch_anchor = launched
        self.launched_at_unix_s = launched_wall
        self.anchor_evidence = {'source': 'process.json', 'launched_monotonic': launched,
                                'launched_at_unix_s': launched_wall}
        if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
            try:
                self.pidfd = os.pidfd_open(pid)
            except OSError:
                self.pidfd = None
        if self.current_runner() is None:
            self.finish('runner_changed_during_bind')
            return
        self.phase = 'waiting_for_control'
        previous = self.previous_trigger
        if isinstance(previous, dict) and previous.get('source') == 'external_cap_watchdog':
            if (previous.get('runner_pid'), previous.get('runner_starttime')) != (pid, identity['starttime']):
                self.finish('cap_recovery_runner_identity_mismatch')
                return
            self.trigger = previous
            age = max(0.0, time.time() - previous['requested_at_unix_s'])
            self.trigger_monotonic = time.monotonic() - age
            self.signal_due = self.trigger_monotonic + ACTION_BOUNDARY_GRACE_S
            saved = self.previous_state or {}
            saved_identity = saved.get('runner') or {}
            if (saved_identity.get('pid'), saved_identity.get('starttime')) == (pid, identity['starttime']):
                self.signals = list(saved.get('signals') or [])
            self.phase = 'recovered_cap_pending'
        self.publish(force=True)

    def current_runner(self):
        current = process_identity(self.identity['pid']) if self.identity else None
        if not current or current['starttime'] != self.identity['starttime'] or current['state'] in {'Z', 'X'}:
            return None
        return current

    def refresh_terminal(self):
        terminal = self.trace.refresh()
        if terminal is not None:
            self.terminal = terminal
        self.run_state, mtime = stable_json(self.trial / 'run_state.json')
        state = self.run_state or {}
        if self.terminal is None and (state.get('terminal') is not None or state.get('status') in TERMINAL_PHASES):
            self.terminal = {'event': 'terminal_run_state', 'phase': state.get('stage'), 'status': state.get('status'),
                             'online_wall_s': state.get('online_wall_s'), 'step': state.get('steps')}
        if self.launch_anchor is not None:
            self.elapsed = max(0.0, time.monotonic() - self.launch_anchor)
        if self.trace.reset_seen_at is not None:
            video = float(((state.get('timing_components') or {}).get('video_render_s')) or 0.0)
            self.control_elapsed = max(0.0, time.monotonic() - self.trace.reset_seen_at - video)
        if self.terminal is not None:
            self.phase = 'finalizing_after_cap' if self.trigger else 'natural_finalization'
        else:
            self.phase = 'cap_requested' if self.trigger else 'monitoring_launch_wall'
        return self.terminal

    def refresh_requests(self):
        # Each token renewal creates a fresh wire directory and resets its local
        # counter. Count all attempted upstream requests, including in-flight
        # requests, across every directory; Codex turns are a different metric.
        requests = list((self.run / 'requests').glob('wire_*/request_*.json'))
        self.count = len(requests)
        completed = set()
        for wire in {path.parent for path in requests}:
            try:
                lines = (wire / 'transport.jsonl').read_text().splitlines()
            except OSError:
                continue
            for line in lines:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                index = record.get('request')
                if isinstance(index, int) and not isinstance(index, bool):
                    completed.add((wire, index))
        # .sse exists while a request is still streaming. Only the transport
        # record, written in its finally block, proves that request has ended.
        self.in_flight = any((path.parent, int(path.stem.removeprefix('request_')))
                             not in completed for path in requests)

    def refresh_descendants(self):
        # Simulator workers have their own sessions; a runner process-group kill
        # alone cannot reclaim them. Remember identity-verified descendants.
        queue = [self.identity['pid']] if self.identity else []
        queue.extend(self.descendants)
        seen = set()
        while queue:
            pid = queue.pop()
            if pid in seen:
                continue
            seen.add(pid)
            if pid in self.descendants:
                current = process_identity(pid)
                if not current or current['starttime'] != self.descendants[pid]['starttime']:
                    continue
            try:
                children = Path(f'/proc/{pid}/task/{pid}/children').read_text().split()
            except OSError:
                continue
            for child in children:
                current = process_identity(int(child))
                if current is not None and current['pid'] != os.getpid():
                    self.descendants[current['pid']] = current
                    queue.append(current['pid'])

    def signal_descendants(self, signum):
        for pid, previous in self.descendants.items():
            current = process_identity(pid)
            if (not current or current['starttime'] != previous['starttime']
                    or current['state'] in {'Z', 'X'}):
                continue
            try:
                # pidfd pins this exact process, preventing reuse after checking.
                if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
                    fd = os.pidfd_open(pid)
                    try:
                        verified = process_identity(pid)
                        if not verified or verified['starttime'] != previous['starttime']:
                            continue
                        signal.pidfd_send_signal(fd, signum)
                    finally:
                        os.close(fd)
                else:
                    os.kill(pid, signum)
                self.signals.append({'signal': signal.Signals(signum).name,
                    'target_kind': 'tracked_descendant', 'target': pid,
                    'verified_starttime': current['starttime'], 'at_unix_s': time.time(), 'sent': True})
            except ProcessLookupError:
                pass

    def preserve_stop_marker(self):
        # Astranomy requires a fresh output directory. Never pre-create the run
        # while stopping startup; write the marker only after the runner creates it.
        if self.trigger is not None and self.trial.is_dir():
            write_json(self.trial / 'operator_stop.request.json', self.trigger, exclusive=True)

    def send(self, signum, *, allow_group=False):
        current = self.current_runner()
        if current is None:
            return False
        pid = self.identity['pid']
        grouped = bool(allow_group and current['pgid'] == pid and os.getpgrp() != pid)
        entry = {'signal': signal.Signals(signum).name, 'target_kind': 'isolated_process_group' if grouped else 'runner_pid',
                 'target': pid, 'verified_starttime': current['starttime'], 'at_unix_s': time.time()}
        try:
            # Recheck group identity immediately; pidfd prevents PID-reuse races for individual signals.
            verified = self.current_runner()
            if verified is None or (grouped and verified['pgid'] != pid):
                return False
            if grouped:
                os.killpg(pid, signum)
            elif self.pidfd is not None:
                signal.pidfd_send_signal(self.pidfd, signum)
            else:
                os.kill(pid, signum)
            entry['sent'] = True
        except ProcessLookupError:
            entry['sent'] = False
            entry['reason'] = 'runner_exited'
        self.signals.append(entry)
        self.publish(force=True)
        return entry['sent']

    def loop(self):
        self.helper.mkdir(parents=True, exist_ok=True)
        self.publish(force=True)
        try:
            while not self.done:
                if self.identity is None:
                    self.bind_runner()
                    if self.done:
                        break
                    if self.identity is None:
                        time.sleep(POLL_S)
                        continue
                self.refresh_descendants()
                self.refresh_terminal()
                self.refresh_requests()
                if self.current_runner() is None:
                    self.signal_descendants(signal.SIGKILL)
                    self.finish('runner_exited')
                    break
                # Astranomy writes summary.json BEFORE cleanup and again after.
                # Only stage=complete proves Codex, simulator and video cleanup
                # has run; keep the wall cap active throughout finalization.
                if ((self.run_state or {}).get('stage') == 'complete'
                        and (self.run / 'summary.json').is_file()):
                    self.finish('result_complete')
                    break
                if self.trigger is None:
                    reasons = []
                    if self.count > self.args.max_calls:
                        reasons.append('attempted_model_calls_exceeded')
                    if self.elapsed is not None and self.elapsed >= self.args.max_wall_seconds:
                        reasons.append('launch_wall_seconds_exceeded')
                    if (self.args.max_control_seconds is not None and self.control_elapsed is not None
                            and self.control_elapsed >= self.args.max_control_seconds):
                        reasons.append('control_seconds_exceeded')
                    if reasons:
                        self.trigger = {'source': 'external_cap_watchdog', 'reason': '+'.join(reasons),
                            'reasons': reasons, 'attempted_model_calls': self.count,
                            'launch_elapsed_s': self.elapsed, 'control_elapsed_s': self.control_elapsed,
                            'max_control_seconds': self.args.max_control_seconds, 'max_calls': self.args.max_calls,
                            'max_wall_seconds': self.args.max_wall_seconds,
                            'call_comparison': 'strictly_greater_than', 'time_comparison': 'greater_than_or_equal',
                            'requested_at_unix_s': time.time(), 'runner_pid': self.identity['pid'],
                            'runner_starttime': self.identity['starttime']}
                        self.trigger_monotonic = time.monotonic()
                        write_json(self.helper / 'cap_trigger.json', self.trigger)
                        self.signal_due = self.trigger_monotonic + (0.0 if self.in_flight or not self.trial.is_dir()
                                                                    else ACTION_BOUNDARY_GRACE_S)
                        self.phase = 'cap_requested'
                        self.publish(force=True)
                if self.trigger is not None:
                    self.preserve_stop_marker()
                    now = time.monotonic()
                    if not self.signals and now >= self.signal_due:
                        self.send(signal.SIGINT)
                    if now - self.trigger_monotonic >= CLEANUP_GRACE_S:
                        self.refresh_descendants()
                        self.send(signal.SIGKILL)
                        self.signal_descendants(signal.SIGKILL)
                        self.finish('cleanup_grace_escalated')
                        break
                self.publish()
                time.sleep(POLL_S)
        finally:
            if self.pidfd is not None:
                os.close(self.pidfd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--helper', type=Path, required=True)
    parser.add_argument('--max-calls', type=int, default=50)
    parser.add_argument('--max-wall-seconds', type=float, default=1800.0)
    parser.add_argument('--max-control-seconds', type=float, default=None)
    args = parser.parse_args()
    if args.max_calls < 0 or not math.isfinite(args.max_wall_seconds) or args.max_wall_seconds <= 0:
        parser.error('caps must be nonnegative calls and positive finite launch wall seconds')
    watchdog = Watchdog(args)
    try:
        watchdog.loop()
    except Exception as error:
        watchdog.phase = 'watchdog_error'
        value = watchdog.snapshot('watchdog_error')
        value['error_type'] = type(error).__name__
        write_json(args.helper / 'cap_watchdog_result.json', value)
        write_json(args.helper / 'cap_watchdog_state.json', value)
        raise


if __name__ == '__main__':
    main()
