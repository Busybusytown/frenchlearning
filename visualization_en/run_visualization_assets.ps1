$ErrorActionPreference = "Stop"

$python = "C:\Users\admin\miniconda3\envs\french_12.6\python.exe"
& $python "$PSScriptRoot\scripts\generate_visualization_assets.py"
