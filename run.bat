@echo off
echo ============================================
echo  Fraud Detection - ML Application
echo ============================================
echo.
python Main.py
if errorlevel 1 (
    echo.
    echo ERROR: Could not start. Install dependencies:
    echo   pip install numpy pandas matplotlib seaborn scikit-learn
    pause
)
