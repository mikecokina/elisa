ELISa for Windows
=================

INSTALL
1. Download or clone this repository and open Windows PowerShell in
   the scripts/windows folder. Use your normal account, not "Run as administrator" for
   the PowerShell window.
2. Check the source of the download and review install-elisa.ps1
   before running it (right-click the file and open in Notepad).
3. Run:

   .\install-elisa.ps1

   Choose 1 (or press Enter) for the pinned ELISa 1.0.0 release,
   or 2 for the latest upstream development branch. Both can be
   installed on the same Windows account. To skip the menu:

   .\install-elisa.ps1 -Channel Stable
   .\install-elisa.ps1 -Channel Dev

IF POWERSHELL BLOCKS THE SCRIPT
Run this read-only check in that same window:

   Get-ExecutionPolicy -List

If MachinePolicy or UserPolicy is set, follow your organization's
policy. If it blocks the installer, ask IT for an approved route.
Do not override a restriction set by IT.

If all five entries are Undefined and your organization allows the
install, Windows PowerShell is using its default Restricted setting.
Allow locally trusted scripts in this window only, then retry:

   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   .\install-elisa.ps1

If it now says "not digitally signed," Windows may have marked the
script as downloaded. Only after verifying the download's source and
reviewing the script, unblock that one file and retry:

   Unblock-File -LiteralPath .\install-elisa.ps1
   .\install-elisa.ps1

RemoteSigned at Process scope ends when you close PowerShell.
Unblock-File removes the download mark from this copy of the script.
Neither command changes machine-wide execution policy. If a new
PowerShell window is needed, repeat the Process step if required;
the extracted script stays unblocked unless you replace it.

PREREQUISITES AND RESTARTS
The script skips Python 3.12 and Git if already available. If WinGet
is missing, it opens Microsoft App Installer and waits for you to
install it. The script refreshes PATH after installing Python and Git.
If it still cannot find either, close all terminal windows, reopen
PowerShell in this folder, and rerun. If an installer requests a
Windows restart, reboot before rerunning.
If the Microsoft Store is unavailable, use IT-approved prerequisites
or, where permitted, install them directly before rerunning:
  Python (leave Python launcher enabled):
    https://www.python.org/downloads/release/python-31210/
  Git (make it available from the command line):
    https://git-scm.com/install/windows

OPEN ELISa
When the installer says Done, double-click ELISa (stable) or
ELISa dev on the desktop. The shortcuts launch directly, with no
channel menu or virtual environment activation. Alternatively run:

   & "$HOME\elisa-stable-win\Scripts\python.exe" -m elisa.ui
   & "$HOME\elisa-dev-win\Scripts\python.exe" -m elisa.ui

Both launchers use the same default local URL. Close the console
for one edition before starting the other.

Keep the console open. If the browser does not open, visit
http://127.0.0.1:7860. Follow any first-run ELISa setup prompts. If the
first launch exits after configuration, launch again from the shortcut.
