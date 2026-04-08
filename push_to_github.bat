@echo off
REM GitHub Push Script for Image Inpainting Project (Windows)

echo ==========================================
echo GitHub Push Setup
echo ==========================================
echo.

REM Check if git is installed
git --version >nul 2>&1
if errorlevel 1 (
    echo X Git is not installed. Please install Git first.
    echo Download from: https://git-scm.com/downloads
    pause
    exit /b 1
)

echo [OK] Git is installed
echo.

REM Initialize git if not already initialized
if not exist .git (
    echo Initializing Git repository...
    git init
    echo [OK] Git repository initialized
) else (
    echo [OK] Git repository already exists
)
echo.

REM Add all files
echo Adding files to Git...
git add .
echo [OK] Files added
echo.

REM Create commit
echo Creating commit...
git commit -m "Initial commit: Image Inpainting with LaMa Model"
echo [OK] Commit created
echo.

REM Get GitHub repository URL
echo ==========================================
echo GitHub Repository Setup
echo ==========================================
echo.
echo Please create a repository on GitHub first:
echo 1. Go to https://github.com/new
echo 2. Create a new repository (e.g., 'image-inpainting-lama')
echo 3. DO NOT initialize with README
echo.
set /p github_user="Enter your GitHub username: "
set /p repo_name="Enter repository name: "
echo.

REM Add remote
set REPO_URL=https://github.com/%github_user%/%repo_name%.git
echo Adding remote: %REPO_URL%

git remote remove origin >nul 2>&1
git remote add origin %REPO_URL%
echo [OK] Remote added
echo.

REM Push to GitHub
echo Pushing to GitHub...
git branch -M main
git push -u origin main

if errorlevel 1 (
    echo.
    echo ==========================================
    echo X Push failed. Please check:
    echo ==========================================
    echo 1. Repository exists on GitHub
    echo 2. You have correct permissions
    echo 3. Your GitHub credentials are correct
    echo.
    echo You may need to use a Personal Access Token instead of password
    echo Generate one at: https://github.com/settings/tokens
) else (
    echo.
    echo ==========================================
    echo [OK] Successfully pushed to GitHub!
    echo ==========================================
    echo.
    echo View your repository at:
    echo https://github.com/%github_user%/%repo_name%
)

echo.
pause
