# CLAUDE.md: Fish Behavior Analysis

## Project
- Goal: classify the feeding state of a tilapia group from video, then drive a feeder that wastes less food.
- Labels: Resting, Hungry, Feeding, Satiated. Event tag: Disturbance.
- Measure for the group: depth and clumping.
- Measure for tracked fish: displacement, speed and acceleration.
- Open question: how to turn individual fish measurements into group behavior. Ask before choosing a method.

## Decisions
<!-- Later: docs/decisions.md -->
- The Pi only records. Processing runs on a laptop or Colab.
- Train on the left eye only.
- The detector must be reliable on the fish it finds, not find every fish.

## Data rules
<!-- Later: docs/data-rules.md -->
- Use the same glare and tank circle settings for training and tracking.
- Keep full-speed video. Smooth positions before calculating speed.
- Box a fish if its head and body, or most of its outline, is visible.

## Commits and pull requests
<!-- Later: docs/git-workflow.md -->
- Commits: `type(scope): description`, one change per commit.
- Never commit to `main`. One topic per PR: what changed, why, how it was checked.

## New files
<!-- Later: docs/code-standards.md -->
- Each version has its own folder. Work only in the version named in the task, and ask if it isn't clear.
- Don't treat an older version as the standard. Ask before copying code or settings from it.
- Inside a version, keep programs we run, shared code and settings in separate folders.
- Start each Python file with what it does and how to run it.
- Ask before adding a new folder or package.

## Checking work
<!-- Later: docs/testing.md -->
- After tracking changes, run the tracker on a 60-second clip, then run the tracking report.
- Show the output. Don't only say it works.

## Known mistakes
- Calibration files must use the same layout that the depth code reads. Check this before connecting them.

## Changing this file
- Add a rule after the same mistake happens twice. Remove rules that are out of date.
- Change it by PR, approved by both teammates.
