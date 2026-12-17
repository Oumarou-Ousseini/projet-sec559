package com.sec559.stegano;

import java.util.zip.CRC32;

/**
 * Coeur de calcul de l'application (Java pur, sans dependance Android), identique a la version Python du projet :
 * DCT 8x8, quantification de type JPEG, cartes d'entree du reseau, extraction du message (Hamming + cle) et
 * estimation de la taille. Verifie par rapport aux valeurs de reference Python (golden.txt).
 */
public final class Sec559Core {
    public static final int B = 8;
    public static final int QMAX = 40;       // seuls les coefficients de pas de quantification <= 40 sont utilises
    public static final int T_CLIP = 8;
    public static final int MAGIC = 0xA5C3;

    private static final double[][] C = new double[B][B];
    private static final int[] JPEG = {
        16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99};

    static {
        for (int u = 0; u < B; u++)
            for (int x = 0; x < B; x++)
                C[u][x] = (u == 0 ? Math.sqrt(1.0 / B) : Math.sqrt(2.0 / B)) * Math.cos((2 * x + 1) * u * Math.PI / (2 * B));
    }

    private Sec559Core() {}

    /** Table de quantification 8x8 (ligne par ligne) pour un facteur de qualite qf. */
    public static int[] tableQuantification(int qf) {
        qf = Math.max(1, Math.min(100, qf));
        double echelle = qf < 50 ? 5000.0 / qf : 200 - 2 * qf;
        int[] q = new int[64];
        for (int i = 0; i < 64; i++) q[i] = (int) Math.max(1, Math.min(255, Math.floor((JPEG[i] * echelle + 50) / 100)));
        return q;
    }

    /** Coefficients quantifies d'un plan Y (valeurs 0..255). Disposition : ((by*nbx + bx)*8 + u)*8 + v. */
    public static int[] coefficients(int[] y, int h, int w, int stride, int qf) {
        int nby = h / B, nbx = w / B;
        int[] q = tableQuantification(qf);
        int[] out = new int[nby * nbx * 64];
        double[][] bloc = new double[B][B], tmp = new double[B][B];
        for (int by = 0; by < nby; by++) {
            for (int bx = 0; bx < nbx; bx++) {
                for (int i = 0; i < B; i++)
                    for (int j = 0; j < B; j++) bloc[i][j] = y[(by * B + i) * stride + bx * B + j] - 128.0;
                for (int u = 0; u < B; u++)                      // tmp = C * bloc
                    for (int j = 0; j < B; j++) {
                        double s = 0;
                        for (int x = 0; x < B; x++) s += C[u][x] * bloc[x][j];
                        tmp[u][j] = s;
                    }
                int base = (by * nbx + bx) * 64;
                for (int u = 0; u < B; u++)                      // F = tmp * C^T
                    for (int v = 0; v < B; v++) {
                        double s = 0;
                        for (int y2 = 0; y2 < B; y2++) s += tmp[u][y2] * C[v][y2];
                        out[base + u * B + v] = (int) Math.rint(s / q[u * B + v]);
                    }
            }
        }
        return out;
    }

    /** Cartes d'entree du reseau : coefficients ecretes a +-T_CLIP, DC mis a 0. Disposition (by, bx, canal). */
    public static float[] cartes(int[] coeffs) {
        float[] c = new float[coeffs.length];
        for (int i = 0; i < coeffs.length; i++) {
            if (i % 64 == 0) continue;
            c[i] = Math.max(-T_CLIP, Math.min(T_CLIP, coeffs[i]));
        }
        return c;
    }

    /** Coefficients utilisables (DC et pas de quantification > QMAX mis a zero). */
    public static int[] vecteurUtilisable(int[] coeffs, int qf) {
        int[] q = tableQuantification(qf);
        int[] v = new int[coeffs.length];
        for (int i = 0; i < coeffs.length; i++) {
            int pos = i % 64;
            v[i] = (pos != 0 && q[pos] <= QMAX) ? coeffs[i] : 0;
        }
        return v;
    }

    public static int compterNonNuls(int[] v) {
        int n = 0;
        for (int x : v) if (x != 0) n++;
        return n;
    }

    /** Melange de Fisher-Yates avec SplitMix64 (identique a src/stego/embed.py::permutation_portable). */
    public static int[] permutationPortable(int n, long cle) {
        int[] a = new int[n];
        for (int i = 0; i < n; i++) a[i] = i;
        long etat = cle;
        for (int i = n - 1; i > 0; i--) {
            etat += 0x9E3779B97F4A7C15L;
            long z = etat;
            z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
            z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
            z ^= (z >>> 31);
            int j = (int) Long.remainderUnsigned(z, i + 1);
            int t = a[i]; a[i] = a[j]; a[j] = t;
        }
        return a;
    }

    public static final class Resultat {
        public final boolean ok;
        public final byte[] charge;
        public Resultat(boolean ok, byte[] charge) { this.ok = ok; this.charge = charge; }
    }

    /** Extrait le message cache avec la cle et le parametre p (Hamming) ; verifie le marqueur et le CRC-32. */
    public static Resultat extraire(int[] v, long cle, int p) {
        int nz = compterNonNuls(v);
        int[] utiles = new int[nz];
        int k = 0;
        for (int i = 0; i < v.length; i++) if (v[i] != 0) utiles[k++] = i;
        int[] ordre = permutationPortable(nz, cle);
        int n = (1 << p) - 1;

        int groupesEntete = (32 + p - 1) / p;
        int[] bits = lireBits(v, utiles, ordre, n, p, groupesEntete);
        if (bits == null) return new Resultat(false, new byte[0]);
        byte[] e = bitsVersOctets(bits, 32);
        int magic = ((e[0] & 0xFF) << 8) | (e[1] & 0xFF);
        int longueur = ((e[2] & 0xFF) << 8) | (e[3] & 0xFF);
        if (magic != MAGIC) return new Resultat(false, new byte[0]);
        int totalBits = (4 + longueur + 4) * 8;
        int[] tout = lireBits(v, utiles, ordre, n, p, (totalBits + p - 1) / p);
        if (tout == null) return new Resultat(false, new byte[0]);
        byte[] m = bitsVersOctets(tout, totalBits);
        CRC32 crc = new CRC32();
        crc.update(m, 0, 4 + longueur);
        long lu = ((m[4 + longueur] & 0xFFL) << 24) | ((m[5 + longueur] & 0xFFL) << 16)
                | ((m[6 + longueur] & 0xFFL) << 8) | (m[7 + longueur] & 0xFFL);
        if (crc.getValue() != lu) return new Resultat(false, new byte[0]);
        byte[] charge = new byte[longueur];
        System.arraycopy(m, 4, charge, 0, longueur);
        return new Resultat(true, charge);
    }

    private static int[] lireBits(int[] v, int[] utiles, int[] ordre, int n, int p, int groupes) {
        if ((long) groupes * n > utiles.length) return null;
        int[] bits = new int[groupes * p];
        for (int g = 0; g < groupes; g++) {
            int s = 0;
            for (int j = 0; j < n; j++) {
                int pos = utiles[ordre[g * n + j]];
                if ((v[pos] & 1) == 1) s ^= (j + 1);
            }
            for (int b = 0; b < p; b++) bits[g * p + b] = (s >> (p - 1 - b)) & 1;
        }
        return bits;
    }

    private static byte[] bitsVersOctets(int[] bits, int nbBits) {
        byte[] out = new byte[(nbBits + 7) / 8];
        for (int i = 0; i < nbBits; i++) if (bits[i] == 1) out[i / 8] |= (byte) (1 << (7 - i % 8));
        return out;
    }

    /** Essaie p = 2..7 et retourne le premier message valide (le CRC fait office de verification). */
    public static Resultat extraireEssayantTousLesP(int[] v, long cle) {
        for (int p = 2; p <= 7; p++) {
            Resultat r = extraire(v, cle, p);
            if (r.ok) return r;
        }
        return new Resultat(false, new byte[0]);
    }

    /** Octets de charge estimes a partir du taux estime (bits par coefficient non nul) : (taux * nz - 64) / 8. */
    public static int estimerOctets(double taux, int nbNonNuls) {
        return (int) Math.max(0, Math.round((taux * nbNonNuls - 64) / 8.0));
    }
}
