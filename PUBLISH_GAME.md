# Share Mini Quoridor as a playable submission

## Current project: native desktop game, not a browser game

Mini Quoridor uses Pygame and PyTorch. A GitHub repository URL displays
the code but does **not** run the game in a web browser. The easiest
faithful playable submission is a downloadable macOS app uploaded to
itch.io (or attached to a GitHub Release).

The trained checkpoint `models/mini_quoridor_rl_v3_last.pth` is in your
local `models/` directory only, not on GitHub. The build must run on the
Mac where the checkpoint exists.

## Build the macOS app

From the root of the project in PyCharm's terminal, after a Git Pull:

```bash
python -m pip install -r requirements.txt
bash build_mac.sh
```

This automatically installs PyInstaller and bundles Python, Pygame,
PyTorch, and the trained model into:

`dist/MiniQuoridor.app`

It also creates the upload-ready ZIP:

`dist/MiniQuoridor-macOS.zip`

Open the .app locally to **test gameplay** before sharing it.
The macOS app may be large because it bundles PyTorch.
Unsigned Mac apps can trigger a Gatekeeper warning on other Macs. If
macOS blocks launching an untrusted download, users may need to allow
it via System Settings > Privacy & Security > Open Anyway; do not
disable security software. For broader public distribution,
Apple Developer ID signing/notarization is recommended.

IMPORTANT: A Mac build only runs on compatible Macs. It is NOT a Windows
.exe. Build an independent Windows package from Windows if required.

## Create an itch.io shareable download link

1. Open https://itch.io/game/new and sign in or create an itch.io account.
2. Set the project title to **Mini Quoridor**; select **Downloadable** as
   the project type.
3. Upload `dist/MiniQuoridor-macOS.zip`. Mark the upload for **macOS**.
4. Set price to **No payments** / free (as preferred), and publish the page.
5. Copy the published URL from the address bar and put it in the
   assignment submission.
6. On another Mac, download the ZIP and verify that the extracted game
   starts and the AI works.

Itch.io hosts the download and gives a shareable project link. This
workflow is **download-and-play**, NOT **play directly in the browser**.

You can alternatively make a release at
https://github.com/eive0217/QuoridorAI/releases/new and attach the
same ZIP; submit the actual release URL once published.

## Want true one-click browser play?

That is a **separate web port**:
Pygame's normal desktop window does not become a web game just by
uploading the Python files. Pygbag can run compatible Pygame games in a
browser, but it does not simply bundle standard desktop PyTorch and
the existing synchronous Pygame loop as-is. A browser version would
need compatible runtime/UI changes and an inference method for the
trained weights (or a clearly disclosed AI replacement).

If your instructor explicitly requires a game that runs in a browser,
do not submit the downloadable Mac app as if it meets that requirement.

## Controls

1 = Play first (blue); 2 = Play second (red);
M = Move; H = Horizontal wall; V = Vertical wall; R = Restart.

Hybrid AI runs automatically:
AI first = heuristic; AI second = trained RL + lookahead.


## Build a Windows version (.exe)

Windows packages must be built **on Windows**. On a Windows PC:

1. Install Python 3.11 or 3.12 (64-bit) and Git or download the project ZIP.
2. Clone/pull `https://github.com/eive0217/QuoridorAI`.
3. Copy your **trained weights** from the Mac into
   `models/mini_quoridor_rl_v3_last.pth` on Windows. The `.pth` is gitignored
   and will not download with a Git clone.
4. In File Explorer, double-click `build_windows.bat` (or run it
   from a Command Prompt opened in the project folder). It installs
   the dependencies, builds the Windows app, and packages the ZIP.
5. Verify that `dist/MiniQuoridor/MiniQuoridor.exe` runs on Windows,
   including playing both first and second. The complete
   `dist/MiniQuoridor` directory must be kept together.
6. Upload `dist/MiniQuoridor-Windows.zip` to itch.io alongside the
   Mac ZIP. Mark it as **Windows** in the upload settings.

The Windows ZIP contains the EXE and required bundled files. Upload
the **ZIP**, not the EXE alone. Test before submitting. Windows
SmartScreen may warn about unsigned apps; signing is needed for
trusted general distribution. The AI retains the original trained
weights (no retraining necessary).
