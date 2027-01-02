set -e
python3 render.py
ffmpeg -loglevel error -y -i v.mp4 -ss 11.9 -t 13 -i in/gate.mp4 -i ov/n_ping.wav -filter_complex "[1:a]aresample=48000,afade=t=in:d=0.1[m];[2:a]aresample=48000,aformat=channel_layouts=stereo,volume=0.75,adelay=6250|6250[p];[m][p]amix=inputs=2:duration=first:normalize=0,afade=t=out:st=12:d=1,alimiter=limit=0.9:level=disabled[a]" -map 0:v -map "[a]" -c:v copy -c:a aac -b:a 192k -t 13 -movflags +faststart out/YB_Security_Number_v2.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,duration -of csv out/YB_Security_Number_v2.mp4
ffmpeg -hide_banner -i out/YB_Security_Number_v2.mp4 -af ebur128=framelog=quiet:peak=true -f null - 2>&1 | grep -E "I:|Peak:"
