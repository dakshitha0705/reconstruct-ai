# T005a: A3 ChArUco mat for objects over about 25 cm

## Goal
In T005, every object 257 mm or longer failed on the A4 mat at least once (it hides the board).
Add an A3 mat, so large objects also get a metric scale and world frame.

## Scope
- Generator: `scripts/calibration/make_charuco_mat.py --paper A3` writes the PDF, the PNG and the
  board JSON (the A4 outputs stay byte-identical).
- Board: 9 x 12 squares of 30 mm (270 x 360 mm on A3), markers 22 mm, ids 100-153 of
  `DICT_5X5_250`. The A4 mat uses ids 0-34 of the same 5x5 family, so the two never confuse each
  other, and the backend can tell which mat is in the images (`select_board`).
- Backend: `load_board("A3")`, `load_boards()`, marker ids in `BoardConfig`, per-board print PNG.
- Benchmark: `python -m rai.bench mat --paper A3` renders the T005 objects on the A3 mat; the
  scorer detects the mat rather than assuming it.

## Acceptance criteria
- The committed A3 PNG is fully detected with its config; neither mat's detector reads the other
  mat; `select_board` picks the right one (tests).
- A synthetic 30 x 25 cm object on the A3 mat gets its scale within 0.3 % (test).
- The A3 benchmark on the 20 T005 objects is run and reported next to the A4 numbers, with the
  previously failing objects listed.
- `ruff check .` and the full `pytest` suite pass.

## Out of scope
- Mats larger than A3 (multi-sheet); a real printed-mat test (needs the user's printer and camera).
