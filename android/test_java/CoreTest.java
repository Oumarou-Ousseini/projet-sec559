package com.sec559.stegano;

import java.nio.file.*;
import java.util.*;

public class CoreTest {
    static Map<String, String> lire(String f) throws Exception {
        Map<String, String> m = new HashMap<>();
        for (String l : Files.readAllLines(Paths.get(f))) { int i = l.indexOf(' '); m.put(l.substring(0, i), l.substring(i + 1)); }
        return m;
    }
    static int[] ints(String s) { String[] t = s.trim().split(" "); int[] a = new int[t.length]; for (int i = 0; i < t.length; i++) a[i] = Integer.parseInt(t[i]); return a; }
    static int fails = 0;
    static void verif(String nom, boolean ok) { System.out.println((ok ? "OK    " : "ECHEC ") + nom); if (!ok) fails++; }

    public static void main(String[] a) throws Exception {
        Map<String, String> g = lire(a[0]);
        int H = Integer.parseInt(g.get("H")), W = Integer.parseInt(g.get("W")), QF = Integer.parseInt(g.get("QF"));
        long cle = Long.parseLong(g.get("CLE")); int P = Integer.parseInt(g.get("P"));
        int[] y = ints(g.get("Y")), coeffs = ints(g.get("COEFFS")), cartesRef = ints(g.get("CARTES")), perm = ints(g.get("PERM1000"));
        int nz = Integer.parseInt(g.get("NZ"));

        int[] c = Sec559Core.coefficients(y, H, W, W, QF);
        int diff = 0; for (int i = 0; i < c.length; i++) if (c[i] != coeffs[i]) diff++;
        verif("coefficients DCT quantifies identiques a Python (" + diff + " differences sur " + c.length + ")", diff == 0);

        float[] cartes = Sec559Core.cartes(c);
        int dc = 0; for (int i = 0; i < cartes.length; i++) if ((int) cartes[i] != cartesRef[i]) dc++;
        verif("cartes du reseau identiques (" + dc + " differences)", dc == 0);

        int[] v = Sec559Core.vecteurUtilisable(c, QF);
        verif("coefficients utilisables non nuls : " + Sec559Core.compterNonNuls(v) + " (Python : " + nz + ")", Sec559Core.compterNonNuls(v) == nz);

        int[] pj = Sec559Core.permutationPortable(1000, cle);
        verif("melange portable identique a Python", Arrays.equals(pj, perm));

        Sec559Core.Resultat r = Sec559Core.extraire(v, cle, P);
        String attendu = new String(HexFormat.of().parseHex(g.get("MESSAGE_HEX")), "UTF-8");
        verif("extraction avec la bonne cle : \"" + new String(r.charge, "UTF-8") + "\"", r.ok && new String(r.charge, "UTF-8").equals(attendu));
        verif("mauvaise cle refusee", !Sec559Core.extraire(v, cle + 1, P).ok);
        Sec559Core.Resultat r2 = Sec559Core.extraireEssayantTousLesP(v, cle);
        verif("essai automatique de tous les p", r2.ok && new String(r2.charge, "UTF-8").equals(attendu));
        verif("estimation de taille (taux 0.2, 20000 coefficients -> " + Sec559Core.estimerOctets(0.2, 20000) + " octets)", Sec559Core.estimerOctets(0.2, 20000) == 492);
        System.out.println(fails == 0 ? "\nTOUS LES TESTS JAVA REUSSIS" : "\n" + fails + " ECHEC(S)");
        System.exit(fails == 0 ? 0 : 1);
    }
}
