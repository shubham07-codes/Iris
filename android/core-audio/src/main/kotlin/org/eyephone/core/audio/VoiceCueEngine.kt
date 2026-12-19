package org.eyephone.core.audio

import android.content.Context
import android.speech.tts.TextToSpeech
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Minimal Text-to-Speech override reserved strictly for CRITICAL hazards where a short
 * 2-3 word callout prevents a collision without drowning out TalkBack or street sounds.
 */
class VoiceCueEngine(
    context: Context,
    private val guidanceSpeechRate: Float = 1.15f,
    private val guidanceMinIntervalMs: Long = 0L
) {
    private var lastGuidanceAt = 0L

    @Volatile
    private var ready = false

    private val tts = TextToSpeech(context.applicationContext) { status ->
        if (status == TextToSpeech.SUCCESS) {
            ready = true
        }
    }.also {
        it.language = Locale.US
        it.setSpeechRate(1.15f)
    }

    fun speakCritical(label: String, distanceMeters: Float, bearing: Float) {
        if (!ready) return
        val dir = when {
            bearing < -0.35f -> "left"
            bearing > 0.35f -> "right"
            else -> "ahead"
        }
        val rounded = ((distanceMeters * 10f).roundToInt() / 10f)
        val phrase = "$label $dir, $rounded meters"
        try {
            tts.speak(phrase, TextToSpeech.QUEUE_FLUSH, null, "eyePhone-critical")
        } catch (_: Throwable) {
        }
    }

    /** Speaks a concise non-metric orientation cue (e.g. "Possible stairs ahead"). */
    @Synchronized
    fun speakGuidance(phrase: String, force: Boolean = false) {
        if (!ready || phrase.isBlank()) return
        val now = android.os.SystemClock.elapsedRealtime()
        if (guidanceMinIntervalMs > 0L && !force) {
            if (tts.isSpeaking || now - lastGuidanceAt < guidanceMinIntervalMs) return
        }
        try {
            if (guidanceMinIntervalMs > 0L) {
                tts.setSpeechRate(guidanceSpeechRate)
                lastGuidanceAt = now
            }
            tts.speak(phrase, TextToSpeech.QUEUE_FLUSH, null, "eyePhone-guidance")
        } catch (_: Throwable) {
        }
    }

    fun release() {
        ready = false
        try {
            tts.stop()
            tts.shutdown()
        } catch (_: Throwable) {
        }
    }
}
