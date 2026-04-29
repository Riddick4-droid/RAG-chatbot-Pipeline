@echo off

REM creating directories
mkdir src
mkdir research

REM creating files
type nul > src\main.py
type nul > src\utils.py
type nul > research\analysis.ipynb
type nul > research\report.docx
type nul > src\__init__.py
type nul > .env
type nul > src\prompt.py
type nul > app.py
type nul > setup.py
type nul > config.py
type nul > requirements.txt

echo Project structure created successfully!
pause