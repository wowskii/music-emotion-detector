# Direction

the original goal of this project was to give a real life "emotion" feedback to chords being played.
currently, i'm basically working on an audio to MIDI converter. i think both can be done. here's my new perspective


emotion detector: possible through the forms of:
- you input your chords, in a bar, and the app tells you what emotions it conveys. great!
- playing in real time and getting "emotion" feedback was the original goal but may be more tricky

midi converter:
- song to midi, all great

but a few questions present themselves

ok your clean chords for the midi converter (make a website btw) are looking good, one issue,
for some reason its super long??? is it because the bpm is in floats?

okay. bpm fixed. what's next?

when the song key is unsure, add a search option (swiss knife?)

OKAY been a while, looking for direction. i could
- replace the current chord classification with Essentia or Madmom, which uses a NN to detect chords that would certainly improve detections
- start by adding the emotion detector to the hf app. that way you'll get the logic of it down. later, you can use that logic in a tool that listens to live chords and constructs a chord progression from it


Its been a while again, all direction is lost, what is the point of doing anything when AI can do it all?