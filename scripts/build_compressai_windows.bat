@echo off
setlocal
cd /d "%~dp0.."

set "VENV=%~1"
if "%VENV%"=="" set "VENV=.venv"

set "VCVARS="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
  for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find VC\Auxiliary\Build\vcvars64.bat`) do set "VCVARS=%%i"
)
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not defined VCVARS if exist "%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%ProgramFiles%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

if not defined VCVARS (
  echo Could not find vcvars64.bat.
  echo Install Visual Studio 2022 Build Tools with the "Desktop development with C++" workload.
  exit /b 1
)

echo Using Visual Studio environment: %VCVARS%
call "%VCVARS%"
if errorlevel 1 exit /b 1

set DISTUTILS_USE_SDK=1
set MSSdk=1

if not exist "%VENV%\Scripts\python.exe" (
  echo Virtual environment not found: %VENV%\Scripts\python.exe
  echo Create it first, then pass its path as the first argument.
  exit /b 1
)

"%VENV%\Scripts\python.exe" -m pip install --no-input --no-build-isolation pybind11 wheel setuptools
if errorlevel 1 exit /b 1

"%VENV%\Scripts\python.exe" -m pip install --no-input --no-build-isolation "compressai==1.2.8"
if errorlevel 1 exit /b 1

echo CompressAI installed successfully in %VENV%.
exit /b 0
