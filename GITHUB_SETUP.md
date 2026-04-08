# GitHub Setup Guide

Follow these steps to push your project to GitHub.

## Step 1: Initialize Git Repository

```bash
cd "D:\CVIP FINAL"
git init
```

## Step 2: Add Files to Git

```bash
git add .
```

## Step 3: Create Initial Commit

```bash
git commit -m "Initial commit: Image Inpainting with LaMa Model"
```

## Step 4: Create GitHub Repository

1. Go to https://github.com
2. Click "New repository" (+ icon in top right)
3. Name: `image-inpainting-lama` (or your preferred name)
4. Description: "Image restoration and inpainting using U-Net based architecture"
5. Choose Public or Private
6. DO NOT initialize with README (we already have one)
7. Click "Create repository"

## Step 5: Connect to GitHub

Replace `yourusername` with your actual GitHub username:

```bash
git remote add origin https://github.com/yourusername/image-inpainting-lama.git
```

## Step 6: Push to GitHub

```bash
git branch -M main
git push -u origin main
```

## Alternative: Using SSH

If you prefer SSH:

```bash
git remote add origin git@github.com:yourusername/image-inpainting-lama.git
git branch -M main
git push -u origin main
```

## What Gets Pushed?

✅ **Included:**
- All Python scripts (.py files)
- README.md and documentation
- requirements.txt
- best_lama_model.pth (trained model - 6.5 MB)
- Training analysis images (.png files)
- .gitignore file

❌ **Excluded (by .gitignore):**
- data/ folders (too large)
- __pycache__/ folders
- Temporary result images
- GFPGAN/ and neuro-deblur/ folders
- Other .pth model checkpoints (except best_lama_model.pth)

## Verify Upload

After pushing, check your GitHub repository:
1. Go to https://github.com/yourusername/image-inpainting-lama
2. Verify files are uploaded
3. Check that README.md displays correctly

## Future Updates

To push future changes:

```bash
git add .
git commit -m "Description of changes"
git push
```

## Troubleshooting

### Large File Error
If you get an error about large files:
```bash
# Remove large files from git
git rm --cached path/to/large/file
# Update .gitignore
# Commit and push again
```

### Authentication Error
If you get authentication errors:
1. Use GitHub Personal Access Token instead of password
2. Or set up SSH keys: https://docs.github.com/en/authentication

### First Time Git Setup
```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```
