from moviepy.editor import VideoFileClip


def convert_to_mp4(input_file, output_file):
    # Load the video
    clip = VideoFileClip(input_file)

    # Re-encode to MP4 (H.264 + AAC) using MoviePy only
    clip.write_videofile(
        output_file,
        codec="libx264",
        audio_codec="aac",
        temp_audiofile="temp-audio.m4a",
        remove_temp=True
    )


if __name__ == "__main__":
    # convert_to_mp4("audio_video.avi", "audio_video.mp4")
    convert_to_mp4("testvideowarp.avi", "testvideowarp.mp4")
