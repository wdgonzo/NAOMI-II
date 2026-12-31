@echo off
rem Talk to NAOMI. The first time it sets everything up (some minutes, about 1.5 GB); after that it just starts.
rem Needs Python 3.10 or newer (python.org), and naomi_words.npz (or mind_space.npz) in this folder.
cd /d "%~dp0"
if exist .talk\ready goto start
echo Setting up, only this once ...
set PY=py -3
%PY% --version >nul 2>&1 || set PY=python
%PY% -c "import sys; sys.exit(sys.version_info < (3, 10))" || (echo This needs Python 3.10 or newer: python.org & pause & exit /b 1)
if exist .talk rmdir /s /q .talk
%PY% -m venv .talk || goto failed
.talk\Scripts\python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu || goto failed
.talk\Scripts\python -m pip install -q -r talk-needs.txt || goto failed
.talk\Scripts\python -c "import nltk; assert all([nltk.download(x, quiet=True) for x in ('wordnet', 'omw-1.4', 'omw-2.0')])" || goto failed
echo ok> .talk\ready
:start
set PYTHONUTF8=1
.talk\Scripts\python consciousness_transformer\scripts\talk.py %*
pause
exit /b
:failed
echo The setup did not work. The lines above say why; starting this again tries once more.
pause
exit /b 1
