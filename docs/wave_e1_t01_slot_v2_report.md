# Wave E.1, Track 1: the CPU gate, version 2

Date: 2026-12-24. Branch `feat/e1-slot-v2`, based on `wave-d-complete` (`9abe5ac`). New files: `tools/evis_slot.py`, `tools/test_evis_slot.py`, this report.

## The short version

- **It is a fair queue now.** Under steady one-slot traffic, a 4-slot job never started within 8 s with version 1 (3 of 3 tries, 100 small jobs went past it each time).
  With version 2 it started after 0.63 to 0.68 s, behind exactly the 4 jobs that were there first.
- **The old command line works unchanged.** `pare_slot.py [--slots N] [--] CMD` behaves the same, apart from the differences listed below.
- **It can be swapped in while version 1 is still running.** Both versions count each other's slots. In a mix of 20 old and 20 new processes on 4 slots, never more than 4 were in use.
- **Tests: 33 of 33, twice, 9.2 s and 9.3 s.** Nine deliberately broken versions of the gate are all caught.
- **One thing to know before the swap:** `PARE_WORKERS` and `PARE_JOBS` are now set to the slots a job was given. Whoever wants 3 workers has to ask for `--slots 3`.

## Swapping it in

```
cd /home/micah/work/pare-ood
install -m 755 wt-e1-slot/tools/evis_slot.py pare_slot.py.new && mv pare_slot.py.new pare_slot.py
```

Nothing has to be drained first. Processes that loaded version 1 before the swap go on with the old code and its random order until they end. `--status` shows how many
slots they hold. On the live gate it said `6 of 6 in use (6 by version 1)` while I worked.

`/tmp/pare_cpu_slots/max_slots` stays the place to change the cap, and it takes effect at once.

## How to use it

| Command | What it does |
|---|---|
| `evis_slot.py --slots 2 -- CMD` | waits its turn for 2 slots |
| `evis_slot.py --fast-lane -- CMD` | one extra slot past the queue, stopped after 45 s (`--timeout S` changes that), exit code 124 |
| `evis_slot.py --exclusive --pin-cpu 4 -- CMD` | waits its turn, then until nothing else runs, then keeps everybody out |
| `evis_slot.py --status [--json]` | who runs, who waits |

```python
with evis_slot.acquire(slots=2, tag="proofs") as lease:
    subprocess.run(cmd, env=lease.env())
```

`lease.env()` has the worker budget in it. `lease.release()` works without `with`, too.

## What was measured

All of it ran in private directories, against the real version 1 code with only its directory changed, on a machine with a load of about 6.5.

| Check | Version 1 | Version 2 |
|---|---:|---:|
| 4-slot job against 8 workers with 0.3 s jobs, cap 4, 3 tries | not started after 8 s, 3 of 3 | 0.63 to 0.68 s |
| Small jobs that started before it | 100 | 4 |
| Time for `true` through the gate, median of 15 (2.3 ms without) | 20.4 ms | 22.4 ms |
| Processor time of 20 waiting processes | not measured | 5.4% of one core |

After a full pool was freed, 20 waiting one-slot jobs were all done within 0.84 s.

The tests also cover: strict order when a later job would fit and the head does not, exactly which jobs may go before a waiting big one (read under the lock), a killed holder
replaced in under 0.5 s, killed waiters, reused process numbers, signals, timeouts, both special modes, and all worker variables.

## What differs from version 1

- **Worker variables.** Version 1 did not touch `PARE_WORKERS`, so a job with one slot could start six workers. `census.py` does that by default. Such jobs are now slower but use what
  they asked for. `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` and `MAKEFLAGS` are still set.
- **Clamped requests** export the slots they got, not the number they asked for.
- **SIGKILL for the gate now ends its command.** Before, the command went on without a slot. The command itself dies at once, the rest of its group at the next look by any
  other gate process.
- **A command that cannot be started** gives 127 or 126 instead of a Python traceback and 1. A command killed by signal N still gives 256 - N, as before.

## Decisions that go beyond the brief

- **A zombie counts as dead.** `os.kill(pid, 0)` still finds a killed process that nobody waited for, so the check in the brief alone would have leaked slots. The start time is
  compared as well, in case a number is used again.
- **A gate inside a gate takes its slots from its caller.** Otherwise it could wait for itself for ever, always so under `--exclusive`. `--exclusive` inside a normal job is refused
  with exit code 2, because it could never start.
- **The fast lane also stands back for an exclusive job that waits for nothing else but the fast lane.** This is one step more than "only an active exclusive job blocks it". Without it,
  one short job after another could keep a timing run out for ever.
- **A timeout sends SIGTERM first and SIGKILL 2 s later,** so that `make` and `ninja` can delete half-written files. The hard limit is 47 s, not 45.

## Limits

- **The fast lane comes on top of the cap:** 6 slots plus 1 is 7 busy cores. If 6 is the most this machine can take, set `max_slots` to 5.
- **A big job at the head leaves slots empty while it waits for enough of them.** That is the price of a strict queue. It is worst with `--exclusive`, which waits for the longest job
  that runs, and everybody behind it waits as well. Workers that hold a slot for 40 minutes should become shorter jobs, and timing runs are best started after the last
  version 1 process is gone.
- **Core dumps of the commands may still be captured.** Both settings from the brief are in place, but the first is reset when the command starts, and Linux does not apply
  a core limit of 0 when dumps go to a program, as they do here (`/wsl-capture-crash`). This is from the kernel's documented behaviour. I did not crash anything to try it.
- **From Python, the gate does not run the commands,** so it can neither stop them after a timeout nor kill them if the holder is killed. Pass `lease.timeout` to `subprocess.run()`.
  Do not call `acquire()` a second time while the same process holds a lease.

## To repeat it

```
/home/micah/envs/simd-bridge/bin/python3 -B tools/test_evis_slot.py
```

The tests only sleep and print, so they ran outside the gate. The comparison with version 1 and the broken versions were one-off scripts and are not in the repo.
