@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cd /d "%~dp0"
cl /nologo /W4 /TC /I firmware\Core\Inc tests\test_core.c firmware\Core\Src\diag_core.c /Fo:build\ /Fe:build\test_core.exe
if errorlevel 1 exit /b 1
build\test_core.exe
