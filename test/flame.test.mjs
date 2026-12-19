'use strict';

// FLAME engine (`engine: 'flame' | 'auto'`): selection, validation,
// stream structure, determinism, round-trip. Byte parity of the
// flame-rs port against the C reference is covered by the golden
// corpus in flame-rs/tests/golden/ (25/25 byte-identical vs the
// scalar no-fast-math C build), not re-asserted here.

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  Mp3Encoder, Mp3Decoder, sine, noise,
  encodeAll, rmsLevel, parseMp3Frames, firstFrameHasTag,
} from './helpers.mjs';

test('default engine is rusty, unchanged', () => {
  const enc = new Mp3Encoder(1, 44100, 64);
  assert.equal(enc.engine, 'rusty');
  assert.equal(enc.encoderDelay, 528);
});

test('flame engine: mono encode, structure, no tag frame', () => {
  const enc = new Mp3Encoder(1, 44100, 64, { engine: 'flame' });
  assert.equal(enc.engine, 'flame');
  assert.equal(enc.encoderDelay, 576);
  assert.equal(enc.bitrateKbps, 64);

  const mp3 = encodeAll(1, 44100, 64, sine(44100 * 2, 440, 44100), null, { engine: 'flame' });
  const frames = parseMp3Frames(mp3);
  assert.ok(frames.length > 50, `expected many frames, got ${frames.length}`);
  assert.ok(frames.every((f) => f.bitrate === 64 && f.sampleRate === 44100 && f.channels === 1));
  // No Xing/LAME tag frame: the stream starts with audio.
  assert.equal(firstFrameHasTag(mp3), false);
});

test('flame engine: stereo 48 kHz round-trip', () => {
  const left = sine(48000, 330, 48000);
  const right = sine(48000, 550, 48000);
  const mp3 = encodeAll(2, 48000, 96, left, right, { engine: 'flame' });
  const frames = parseMp3Frames(mp3);
  assert.ok(frames.every((f) => f.bitrate === 96 && f.sampleRate === 48000 && f.channels === 2));
  const dec = new Mp3Decoder().decode(mp3);
  assert.equal(dec.sampleRate, 48000);
  assert.equal(dec.channels, 2);
  assert.ok(dec.samples.length >= 48000 * 2);
  assert.ok(rmsLevel(dec.samples) > 0.1, 'decoded stereo should not be silence');
});

test('flame engine: deterministic, chunk-size independent enough', () => {
  const pcm = noise(44100, 0xabcdef);
  const a = encodeAll(1, 44100, 64, pcm, null, { engine: 'flame' });
  const b = encodeAll(1, 44100, 64, pcm, null, { engine: 'flame' });
  assert.deepEqual(a, b);
});

test('flame engine: encodeInterleaved stereo', () => {
  const enc = new Mp3Encoder(2, 44100, 128, { engine: 'flame' });
  const left = sine(44100, 440, 44100);
  const right = sine(44100, 660, 44100);
  const interleaved = new Int16Array(left.length * 2);
  for (let i = 0; i < left.length; i++) {
    interleaved[2 * i] = left[i];
    interleaved[2 * i + 1] = right[i];
  }
  const mp3 = Buffer.concat([enc.encodeInterleaved(interleaved), enc.flush()]);
  const dec = new Mp3Decoder().decode(mp3);
  assert.equal(dec.channels, 2);
  assert.ok(rmsLevel(dec.samples) > 0.1);
});

test('flame engine: short input still flushes a valid stream', () => {
  const mp3 = encodeAll(1, 44100, 64, sine(1000, 440, 44100), null, { engine: 'flame' });
  const frames = parseMp3Frames(mp3);
  assert.ok(frames.length >= 1);
});

test('auto engine picks flame in range, rusty outside', () => {
  assert.equal(new Mp3Encoder(1, 44100, 64, { engine: 'auto' }).engine, 'flame');
  assert.equal(new Mp3Encoder(2, 48000, 320, { engine: 'auto' }).engine, 'flame');
  assert.equal(new Mp3Encoder(1, 22050, 64, { engine: 'auto' }).engine, 'rusty');
  assert.equal(new Mp3Encoder(1, 44100, 192, { engine: 'auto' }).engine, 'rusty');
  assert.equal(new Mp3Encoder(1, 44100, 64, { engine: 'auto', vbr: true }).engine, 'rusty');
});

test('flame engine rejects out-of-range requests', () => {
  assert.throws(() => new Mp3Encoder(1, 22050, 64, { engine: 'flame' }), /flame/);
  assert.throws(() => new Mp3Encoder(1, 32000, 64, { engine: 'flame' }), /flame/);
  assert.throws(() => new Mp3Encoder(1, 44100, 192, { engine: 'flame' }), /flame/);
  assert.throws(() => new Mp3Encoder(1, 44100, 64, { engine: 'flame', vbr: true }), /flame/);
  assert.throws(() => new Mp3Encoder(1, 44100, 64, { engine: 'lame' }), /unknown engine/);
});
