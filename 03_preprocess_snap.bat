@echo off
rem Run the SNAP graph on every downloaded scene that is not processed yet.
set "GPT=C:\Program Files\esa-snap\bin\gpt.exe"
if not exist data\processed\s1 mkdir data\processed\s1

for %%f in (data\raw\s1\*.zip) do (
    if not exist "data\processed\s1\%%~nf.tif" (
        echo Processing %%~nf
        "%GPT%" graphs\s1_preproc.xml -Pinput="%%f" -Poutput="data\processed\s1\%%~nf.tif" -c 2G -q 4
    )
)
echo All scenes done.