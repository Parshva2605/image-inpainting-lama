#!/bin/bash

# GitHub Push Script for Image Inpainting Project
# This script will initialize git and push to GitHub

echo "=========================================="
echo "GitHub Push Setup"
echo "=========================================="
echo ""

# Check if git is installed
if ! command -v git &> /dev/null
then
    echo "❌ Git is not installed. Please install Git first."
    echo "Download from: https://git-scm.com/downloads"
    exit 1
fi

echo "✓ Git is installed"
echo ""

# Initialize git if not already initialized
if [ ! -d .git ]; then
    echo "Initializing Git repository..."
    git init
    echo "✓ Git repository initialized"
else
    echo "✓ Git repository already exists"
fi
echo ""

# Configure git (if not configured)
echo "Checking Git configuration..."
if [ -z "$(git config user.name)" ]; then
    read -p "Enter your name: " username
    git config user.name "$username"
fi

if [ -z "$(git config user.email)" ]; then
    read -p "Enter your email: " useremail
    git config user.email "$useremail"
fi
echo "✓ Git configured"
echo ""

# Add all files
echo "Adding files to Git..."
git add .
echo "✓ Files added"
echo ""

# Create commit
echo "Creating commit..."
git commit -m "Initial commit: Image Inpainting with LaMa Model"
echo "✓ Commit created"
echo ""

# Get GitHub repository URL
echo "=========================================="
echo "GitHub Repository Setup"
echo "=========================================="
echo ""
echo "Please create a repository on GitHub first:"
echo "1. Go to https://github.com/new"
echo "2. Create a new repository (e.g., 'image-inpainting-lama')"
echo "3. DO NOT initialize with README"
echo ""
read -p "Enter your GitHub username: " github_user
read -p "Enter repository name: " repo_name
echo ""

# Add remote
REPO_URL="https://github.com/$github_user/$repo_name.git"
echo "Adding remote: $REPO_URL"

if git remote | grep -q origin; then
    git remote set-url origin "$REPO_URL"
else
    git remote add origin "$REPO_URL"
fi
echo "✓ Remote added"
echo ""

# Push to GitHub
echo "Pushing to GitHub..."
git branch -M main
git push -u origin main

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Successfully pushed to GitHub!"
    echo "=========================================="
    echo ""
    echo "View your repository at:"
    echo "https://github.com/$github_user/$repo_name"
else
    echo ""
    echo "❌ Push failed. Please check:"
    echo "1. Repository exists on GitHub"
    echo "2. You have correct permissions"
    echo "3. Your GitHub credentials are correct"
fi
