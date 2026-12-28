# Batch generation and review

[Quick start](../README.md) · [Spherical checks](verification.md) · [CPU and GPU setup](../DEPENDENCIES.md)

## A first batch in two minutes

Choose **Infinity · Spherical**, keep **StudioGlass**, and click **Presets → Load example settings**. Choose **Batch**, set the total to 10 and click **Generate 10 lenses**. When the search finishes, open **Thresholds**, tick **RMS radius** and type **3**. Tick **Distortion** and type **1**. Values under the labels come from the selected design. Red measurements miss an active limit.

Open **Review**, click the RMS column to sort, and select one or more rows with Shift or Ctrl. **Reject** excludes the selected designs. **Auto** returns them to the current thresholds. Double-click a row to inspect its optical layout. Sorting never changes lens numbers.

![Sorting a 100-design review after changing thresholds](review.png)

On this Windows CPU example, seed 24681 produced 100 spherical designs at 50 mm, f/5.6, 10° half field, five elements and automatic groups and stop. Applying RMS ≤ 3 µm, distortion ≤ 1% and image gap ≥ 5 mm **after** generation kept 19 designs. Clearing those limits restored all 100. Setting them **before** generation instead asks the solver to keep searching for 100 accepted results until a stop condition applies. This example describes one catalog, backend and seed.

## Decide what to vary

The **Parameters** tab accepts numerical edits and sliders. The spherical sliders cover a quick range. You can type values outside that range within the bounds in the tooltip. Scroll to reach additional parameters. The seed and batch controls stay visible.

- **Single** requests one accepted design.
- **Batch** requests 2–100 accepted designs at the same inputs. The search can vary the initial bend, glass or layout subject to the selected system and controls.
- **Sweep** shares that total across evenly spaced values of one numeric setting. Click the range below **Sweep** to change the setting, endpoints and number of distinct values. The range replaces the corresponding fixed control. Switch to **Batch** to edit that fixed value again.

![A six-lens sweep plan with three distinct focal lengths](sweep-dialog.png)

For a six-lens batch, a 35–65 mm sweep with three values assigns two targets each to 35, 50 and 65 mm. Endpoints are inclusive. A descending sweep works too. A range that would round two points to the same value is rejected. If the total does not divide evenly, earlier values get one extra request each until the remainder is used up. The budget uses the same rule. The solver alternates among settings with open targets and remaining budget. It never moves an unmet quota to an easier setting.

**Run report → Sweep coverage** shows requested, accepted and missing counts per setting at the end of generation. The original counts stay fixed when you change limits or review the batch later. Each reviewed lens retains its actual target in the review log.

## Search budgets

| System | Budget | Stop conditions |
| --- | --- | --- |
| Infinity and finite spherical | **Rounds**. Each round proposes 192 seeds on CPU or 512 on GPU and selects up to 12 candidates for verification | Target filled, budget exhausted, eight consecutive empty rounds at a setting, cancellation or worker error |
| Macro, object and double telecentric, periscope and anamorphic | **Attempts**. Each attempt fits and checks one independently seeded candidate on CPU | Target filled, budget exhausted, cancellation or worker error |

The upper limit is 1,000 rounds or attempts. Changing target count suggests a new budget, which you can edit. A run may return fewer lenses than requested. If an entire run has no result, check **Run report**. Unsolvable cases count in that report, even when no prescription can be drawn.

Switching systems preserves the last batch, input controls and decisions for each system until you quit. A new run in the same system replaces the previous batch as results arrive. When a failed or cancelled run keeps a previous batch visible, the status line says so. **Review rejected** opens any measured rejections from that run in place of the old batch. Export a batch you want to keep before moving on. **Cancel** preserves delivered results.

**Presets → Save preset…** saves the current input choices, seed or random-seed setting, search budget, sweep, enabled limits and glass selection fingerprint. **Open preset…** checks those settings and looks for a matching local catalog. Import the same optical data if it is unavailable. Loading a preset can reclassify a batch but never runs a solver or imports a lens. New runs use the selected library. Results keep their original glasses.

## What gets accepted

Each family has required checks and optional limits. The fixed spherical protocol requires complete traces and a geometric RMS radius of at most 25 µm on every check grid. The other modes have different required checks and default thresholds, detailed under [vision](vision.md), [periscope](periscope.md) and [anamorphic](anamorphic.md). A measurement marked N/A does not apply to that design. Thresholds use stored precision, so inspect the tooltip for close calls.

- **Accepted** means the required checks passed and the active limits were met, or the user explicitly kept a physically valid design.
- **Rejected** means a user limit failed or a manual rejection is in force. A manual decision persists across threshold edits until **Auto** is chosen. **Override** records a deliberate exception without altering the measurements.
- **Invalid** means a required check failed. Manual acceptance is disabled, even in a multi-selection. The **Rejected** list includes these rows.
- The app retains up to 100 measured rejections for inspection per run, in addition to generated acceptances. Reclassification operates on this finite list. Lowering a threshold after a run does not launch replacement searches. Releasing a limit can reveal more valid lenses than the original target.
- Spherical **Thresholds → More…** includes optional layout deduplication for new runs. It does not remove earlier rows. Similarity, shared seeds and repeated physical layouts require separate consideration before a machine-learning split. An accepted count is not an independent-family count.

## Files

| Command | File | Contents |
| --- | --- | --- |
| **Presets → Save preset…** | `lensgenerator.preset.1` | Reusable inputs and glass fingerprint, without catalog rows |
| **Run report → Save run JSON** | `lensgenerator.run.1` or `lensgenerator.application-run.1` | Original settings, elapsed time, counts and sweep coverage. Spherical runs include the seed trajectory and measured acceptances. The other solvers record outcomes per attempt. |
| **Export → Save review log** | `lensgenerator.review.1` | Current inspectable lenses including rejections, measurements, limits, manual decisions and any sweep point |
| **Export current lens / Export accepted** for finite | `lensgenerator.finite.1` | Experimental spherical records, fixed plane, glass data, first-order results and verification |
| **Export current lens / Export accepted** for application-specific modes | `lensgenerator.application.1` | Native prescription, request, evaluation evidence, review flags, field samples, table and layout |
| **Save accepted prescriptions as JSON** for either spherical mode | `lensgenerator.application.1` | Spherical designs under `lenses[].design`, first-order data and review decisions |
| **Export current lens / Export accepted** with POWER suffix | `optical.matched.1` | Infinity only. A separately verified [POWER folder](verification.md#training-exchange) |

The batch export includes all accepted rows in the current optical system, regardless of the list filter. JSON preserves `review.manual` as null, true or false, independently of `threshold_pass` and `physical_pass`. The POWER format retains its existing schema. Save the review log alongside it if you need the decisions. No data enters training automatically. Prescription exports may contain the glasses used. Check catalog permissions before sharing.

## Reproduce the checks

Run from the repository root in Windows PowerShell. All checks use temporary outputs. Add `--screens` to the three GUI scripts to refresh local screenshots. Add `--power` to the sweep script to verify the mixed-focal-length POWER round trip with the optional training writer.

```powershell
& '.\Start Lens Generator.cmd' --prepare
$python = '.\.venv\Scripts\python.exe'
foreach ($check in 'test_engine','test_debug','test_vision','test_periscope','test_anamorphic','test_preview','test_systems','test_sweep') {
    & $python -B -X utf8 ".\checks\$check.py"
    if ($LASTEXITCODE -ne 0) { throw "$check failed" }
}
```
