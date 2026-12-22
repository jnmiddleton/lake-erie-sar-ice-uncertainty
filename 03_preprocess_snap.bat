@echo off
rem Run the SNAP graph on every unzipped scene (.SAFE folder) not processed yet.
set "GPT=C:\Program Files\esa-snap\bin\gpt.exe"
if not exist data\processed\s1 mkdir data\processed\s1

for /d %%d in (data\raw\s1\*.SAFE) do (
    if not exist "data\processed\s1\%%~nd.tif" (
        echo %time%  Processing %%~nd
        "%GPT%" graphs\s1_preproc.xml -Pinput="%%d\manifest.safe" -Poutput="data\processed\s1\%%~nd.tif" -c 10G -q 14
    )
)
echo %time%  All scenes done.