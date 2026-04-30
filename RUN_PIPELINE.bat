@echo off
SETLOCAL
SET "PROJECT=D:\MUST UNI\EdgePhish-5G-Research"
SET "VENV=%PROJECT%\.venv\Scripts"
SET "PYTHON=%VENV%\python.exe"
SET "PIP=%VENV%\pip.exe"

cd /d "%PROJECT%"

echo ============================================================
echo   EdgePhish-5G Research Pipeline — Launcher
echo ============================================================
echo.

REM Check Python exists
IF NOT EXIST "%PYTHON%" (
    echo [ERROR] venv not found at %VENV%
    echo         Run: python -m venv .venv
    echo         Then re-run this script.
    pause & exit /b 1
)

REM ── Step 1: Install missing dependencies ──────────────────────
echo [Step 1/5] Installing missing dependencies...
"%PIP%" install transformers pyarrow --quiet
IF %ERRORLEVEL% NEQ 0 (
    echo [ERROR] pip install failed. Check internet connection.
    pause & exit /b 1
)
echo   Done.

REM ── Step 2: Pre-flight validation ─────────────────────────────
echo.
echo [Step 2/5] Running pre-flight dataset validation...
"%PYTHON%" validate_dataset.py
IF %ERRORLEVEL% NEQ 0 (
    echo [FATAL] Validation failed. Pipeline will NOT run.
    echo         Check the output above for details.
    pause & exit /b 2
)

REM ── Step 3: Run full pipeline ──────────────────────────────────
echo.
echo [Step 3/5] Running full EdgePhish-5G Hybrid Pipeline...
echo   (This will take a long time — DistilBERT training on CPU)
echo   Monitor progress at: outputs\logs\pipeline.log
echo.
"%PYTHON%" pipelines\run_pipeline.py --config configs\main_config.yaml
IF %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Pipeline failed. Exit code: %ERRORLEVEL%
    echo         Check outputs\logs\pipeline.log for details.
    pause & exit /b 3
)

REM ── Step 4: Generate figures ────────────────────────────────────
echo.
echo [Step 4/5] Generating paper figures and tables...
"%PYTHON%" pipelines\generate_figures.py
IF %ERRORLEVEL% NEQ 0 (
    echo [WARN] Figure generation failed (non-fatal).
    echo        Check outputs\logs\ for details.
)

REM ── Step 5: Summary ─────────────────────────────────────────────
echo.
echo ============================================================
echo   PIPELINE COMPLETE
echo ============================================================
echo   Figures  : %PROJECT%\outputs\figures\
echo   Tables   : %PROJECT%\outputs\tables\
echo   Metrics  : %PROJECT%\outputs\metrics.json
echo   Logs     : %PROJECT%\outputs\logs\pipeline.log
echo   Checkpoint: %PROJECT%\outputs\artifacts\final_model.pt
echo ============================================================
pause
