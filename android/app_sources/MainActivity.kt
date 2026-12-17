package com.sec559.stegano

import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ProgressBar
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import org.json.JSONObject
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread
import kotlin.math.max

/**
 * Application hors ligne : detection d'un message cache dans une video, estimation de sa taille et
 * extraction avec une cle. Aucune connexion reseau n'est utilisee.
 */
class MainActivity : AppCompatActivity() {

    companion object {
        const val MAX_FRAMES = 12     // nombre de frames analysees
        const val PAS = 2             // une frame sur deux
    }

    private var uriVideo: Uri? = null
    private lateinit var sortie: TextView
    private lateinit var btnAnalyser: Button
    private lateinit var progression: ProgressBar
    private lateinit var champCle: EditText

    private val choisirVideo = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri != null) {
            uriVideo = uri
            sortie.text = "Vidéo choisie :\n$uri"
            btnAnalyser.isEnabled = true
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        sortie = findViewById(R.id.sortie)
        btnAnalyser = findViewById(R.id.btnAnalyser)
        progression = findViewById(R.id.progression)
        champCle = findViewById(R.id.champCle)
        findViewById<Button>(R.id.btnChoisir).setOnClickListener { choisirVideo.launch(arrayOf("video/*")) }
        btnAnalyser.setOnClickListener {
            val uri = uriVideo ?: return@setOnClickListener
            val cle = champCle.text.toString().trim().toLongOrNull()
            lancerAnalyse(uri, cle)
        }
    }

    private fun lancerAnalyse(uri: Uri, cle: Long?) {
        btnAnalyser.isEnabled = false
        progression.visibility = View.VISIBLE
        sortie.text = "Analyse en cours..."
        thread {
            val texte = try {
                analyser(uri, cle)
            } catch (e: Exception) {
                "Erreur : ${e.javaClass.simpleName} : ${e.message}"
            }
            runOnUiThread {
                sortie.text = texte
                progression.visibility = View.GONE
                btnAnalyser.isEnabled = true
            }
        }
    }

    private fun analyser(uri: Uri, cle: Long?): String {
        val t0 = System.currentTimeMillis()
        val config = JSONObject(assets.open("app_config.json").bufferedReader().use { it.readText() })
        val seuil = config.getDouble("seuil_detection")
        val qf = config.getInt("qf")
        val h = config.getInt("blocs_h") * 8
        val w = config.getInt("blocs_w") * 8
        val octets = assets.open(config.getString("modele")).use { it.readBytes() }
        val modele = ByteBuffer.allocateDirect(octets.size).order(ByteOrder.nativeOrder())
        modele.put(octets)
        modele.rewind()
        val interpreter = Interpreter(modele)
        try {
            val frames = lireFramesY(uri, w, h, MAX_FRAMES, PAS)
            if (frames.isEmpty()) return "Aucune image lue dans la vidéo."
            var sommeDet = 0.0
            var sommeTaux = 0.0
            var sommeNz = 0L
            var message: String? = null
            for (y in frames) {
                val coeffs = Sec559Core.coefficients(y, h, w, w, qf)
                val cartes = Sec559Core.cartes(coeffs)
                val entree = ByteBuffer.allocateDirect(cartes.size * 4).order(ByteOrder.nativeOrder())
                entree.asFloatBuffer().put(cartes)
                val res = Array(1) { FloatArray(2) }          // [detection, taux]
                interpreter.run(entree, res)
                sommeDet += res[0][0]
                sommeTaux += res[0][1]
                val v = Sec559Core.vecteurUtilisable(coeffs, qf)
                sommeNz += Sec559Core.compterNonNuls(v).toLong()
                if (cle != null && message == null) {
                    val r = Sec559Core.extraireEssayantTousLesP(v, cle)
                    if (r.ok) message = String(r.charge, Charsets.UTF_8)
                }
            }
            val n = frames.size
            val det = sommeDet / n
            val taux = max(0.0, sommeTaux / n)
            val nz = (sommeNz / n).toInt()
            val sb = StringBuilder()
            sb.append(if (det >= seuil) "RESULTAT : MESSAGE PROBABLEMENT CACHE\n" else "RESULTAT : aucun message detecte\n")
            sb.append(String.format("Score de detection : %.3f (seuil %.3f)\n", det, seuil))
            sb.append("Frames analysees : $n\n")
            if (det >= seuil) {
                sb.append(String.format("Taux d'insertion estime : %.3f bit/coefficient\n", taux))
                sb.append("Taille estimee du message : environ ${Sec559Core.estimerOctets(taux, nz)} octets par frame\n")
            }
            if (cle == null) {
                sb.append("\nSaisissez une cle pour tenter d'extraire le message.\n")
            } else if (message != null) {
                sb.append("\nMESSAGE EXTRAIT (cle $cle) :\n${message.take(300)}\n")
            } else {
                sb.append("\nAucun message extrait avec la cle $cle.\n")
            }
            sb.append("\nDuree : ${(System.currentTimeMillis() - t0) / 1000.0} s")
            return sb.toString()
        } finally {
            interpreter.close()
        }
    }

    /** Lit les plans Y bruts (sans conversion de couleur) des premieres frames, recadres en haut a gauche (w x h). */
    private fun lireFramesY(uri: Uri, w: Int, h: Int, maxFrames: Int, pas: Int): List<IntArray> {
        val extractor = MediaExtractor()
        extractor.setDataSource(this, uri, null)
        var piste = -1
        for (i in 0 until extractor.trackCount) {
            val mime = extractor.getTrackFormat(i).getString(MediaFormat.KEY_MIME) ?: ""
            if (mime.startsWith("video/")) {
                piste = i
                break
            }
        }
        if (piste < 0) {
            extractor.release()
            throw IllegalStateException("Aucune piste video dans ce fichier")
        }
        extractor.selectTrack(piste)
        val format = extractor.getTrackFormat(piste)
        val mime = format.getString(MediaFormat.KEY_MIME)!!
        format.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
        val codec = MediaCodec.createDecoderByType(mime)
        val resultat = ArrayList<IntArray>()
        try {
            codec.configure(format, null, null, 0)
            codec.start()
            val info = MediaCodec.BufferInfo()
            var finEntree = false
            var fini = false
            var compteur = 0
            while (!fini && resultat.size < maxFrames) {
                if (!finEntree) {
                    val i = codec.dequeueInputBuffer(10000)
                    if (i >= 0) {
                        val buf = codec.getInputBuffer(i)!!
                        val taille = extractor.readSampleData(buf, 0)
                        if (taille < 0) {
                            codec.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            finEntree = true
                        } else {
                            codec.queueInputBuffer(i, 0, taille, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }
                val o = codec.dequeueOutputBuffer(info, 10000)
                if (o >= 0) {
                    val image = codec.getOutputImage(o)
                    if (image == null) {
                        codec.releaseOutputBuffer(o, false)
                        throw IllegalStateException("Le decodeur ne fournit pas le plan Y brut de cette video")
                    }
                    if (compteur % pas == 0 && resultat.size < maxFrames) {
                        if (image.width < w || image.height < h) {
                            val l = image.width
                            val hh = image.height
                            image.close()
                            codec.releaseOutputBuffer(o, false)
                            throw IllegalStateException("Video trop petite : ${l}x$hh (minimum ${w}x$h)")
                        }
                        resultat.add(copierY(image, w, h))
                    }
                    compteur++
                    image.close()
                    codec.releaseOutputBuffer(o, false)
                    if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) fini = true
                }
            }
        } finally {
            try {
                codec.stop()
            } catch (e: Exception) {
            }
            codec.release()
            extractor.release()
        }
        return resultat
    }

    private fun copierY(image: Image, w: Int, h: Int): IntArray {
        val plan = image.planes[0]
        val buf = plan.buffer
        val ligne = plan.rowStride
        val pas = plan.pixelStride
        val y = IntArray(w * h)
        for (r in 0 until h) {
            for (c in 0 until w) {
                y[r * w + c] = buf.get(r * ligne + c * pas).toInt() and 0xFF
            }
        }
        return y
    }
}
