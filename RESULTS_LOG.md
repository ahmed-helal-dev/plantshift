# Results log

Decisions made after the PlantDoc scores were known. Everything listed here is **post hoc**: it is reported
separately and never replaces the main result.

## December 23, 2026: the attempted fix (written before running it)

**What we saw.** 50 random PlantDoc errors of the final model (seed 0) were sorted by main cause
(`outputs/failures/failure_sheet.csv`). The largest group is *similar disease, same crop*. The next groups are
*non-leaf part or watermark*, *wrong crop* and *multiple leaves / whole plant*.

**Fix we try.** Test-time augmentation (`21_evaluate.py --tta`): the average of seven views of each photo (the
photo, its mirror image and five 80% crops). It needs no retraining.

**Which group it is for.** *Multiple leaves / whole plant* and small symptoms, because the crops zoom in and look
more like the lab photos. It is **not** aimed at the largest group. We know no cheap fix for look-alike diseases, so
for them we report how often the right answer is among the top three.

**What we expect.** A small gain in macro-F1, and almost no change for look-alike diseases.

**What we will report.** Macro-F1 with and without the fix on the full PlantDoc test set for all three seeds, with a
paired 95% bootstrap interval, whatever the result is.

**Result, seed 0 (added after running it).** Macro-F1 went from 0.314 to 0.334: +0.020, 95% interval +0.007 to +0.032.
The other two seeds follow when they are trained.

**Was our reason right? Not shown.** The fix repaired 124 photos and broke 70. It repaired 0 of the 8 *multiple leaves* photos in
our sample, and over all errors it helped look-alike conditions (45 of 550) about as often as wrong crops (79 of 1,053).
So the gain is real for this model, but it does not come mainly from the group we aimed at.

**Final result, all three seeds (added at 21:51).** Macro-F1 went from 0.318 to 0.329: +0.011, paired 95% interval +0.002 to
+0.019. The gain in the single runs is +0.020, +0.012 and +0.001. So seed 0 made the fix look better than it is on average.
