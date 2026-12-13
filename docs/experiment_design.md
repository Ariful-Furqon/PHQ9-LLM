# Desain Eksperimen: Apa yang Harus Diukur Secara Lokal? Responden Simulasi LLM, Struktur Pinjaman, dan Item Bunuh Diri pada PHQ-9

Status: draf 6 (2026-12-12), **arah dikunci**: setiap komponen data PHQ-9 dibandingkan pada setiap sumbernya (Bagian 1.5). Perubahan dari draf 4:
- Pusat paper pindah dari "LLM meratakan perbedaan negara" ke **pertanyaan praktis**: untuk data PHQ-9 per item di populasi baru, bagian mana yang bisa dipinjam atau disimulasikan, dan bagian mana yang harus diukur secara lokal?
- Flattening lintas populasi menjadi bagian diagnosis, bukan klaim utama, karena sudah dilaporkan untuk survei umum (Wang 2026).
- Item 9 menjadi hasil utama tersendiri.
- KG, A8, dan LoRA menjadi cara perbaikan yang diuji, bukan kontribusi.
- Klaim dan posisi terhadap studi lain disusun ulang (Bagian 1 dan 2.9).

Draf 4 dan draf 3 ada di riwayat git.
Keputusan yang tetap berlaku: hanya LLM open-weight; audit naskah lama dilebur menjadi studi motivasi singkat.

## 1. Klaim paper

**Judul kerja:** *What must be measured locally? Simulated respondents, borrowed structure, and suicidal ideation in PHQ-9 data from seven real samples*

**Klaim pusat (didukung pilot; uji LLM dengan data lokal dan uji ketahanan item 9 selesai):**

> *When PHQ-9 data are needed for a new population, the parts are not equal. How symptoms go together can be borrowed from other populations about as well as it can be estimated from 100 local respondents. Severity and suicidal ideation cannot be obtained reliably from other populations or from LLMs: on average, LLMs estimate them worse than five local respondents do.*

**Masalah.** Data PHQ-9 sintetis dari LLM mulai dipakai, termasuk untuk populasi tanpa survei besar (misalnya Villarreal-Zegarra 2026 di Peru). Peneliti di posisi itu punya dua pilihan: mensimulasikan responden, atau mengumpulkan sampel kecil. Belum ada bukti tingkat item untuk memilih di antara keduanya.

### 1.1 Susunan klaim

| | Klaim | Studi | Bukti saat ini | Yang menggugurkannya |
|---|---|---|---|---|
| **K1 (utama)** | Komponen data PHQ-9 tidak setara: korelasi antar-item bisa dipinjam dari populasi lain, sedangkan tingkat keparahan dan item 9 harus diukur lokal. LLM bukan sumber yang baik untuk ketiganya. | 3 | **Sedang–kuat.** 7 sampel, 3 model (Bagian 1.4 dan 1.5). LLM yang diberi data lokal yang sama tetap kalah (Bagian 1.4). | LLM yang diberi data lokal yang sama menyamai model statistik; atau korelasi pinjaman gagal di sampel baru. |
| **K2 (diubah 2026-12-12, aturan 6)** | Prevalensi item 9 pada responden simulasi ditentukan oleh prompt dan model, bukan oleh populasi yang disimulasikan. | 2 | **Cukup kuat untuk pilot.** 3 model × 3 sampel × 9 varian prompt tanpa keparahan individu: 0–75%, sedangkan nyata 9–62% (Bagian 1.2). Versi lama ("item 9 hilang") gugur. | Varian prompt yang wajar mengikuti perbedaan prevalensi nyata antar-sampel. |
| **K3 (pendukung)** | LLM menghilangkan sebagian besar jarak antar-populasi; urutannya terjaga sebagian, tergantung model. | 2 | **Sedang.** Kemiringan 0,03 (Qwen), 0,22 (Llama), 0,17 (gpt-oss), ideal 1. Spearman 0,86, 0,82, dan 0,43. Hanya 7 sampel. | Kemiringan mendekati 1 pada model lebih besar atau persona lebih kaya. |
| **K4 (pendukung)** | Pengetahuan dari satu populasi (NHANES) tidak memperbaiki populasi yang jauh berbeda, lewat prompt, decoding, maupun fine-tuning. | 3 | **Sedang.** Bangladesh: semua generator berbasis NHANES C2ST ≥ 0,91. Di Meksiko A8 mencapai 0,68, mungkin kebetulan karena tingkat LLM dekat dengan tingkat Meksiko. | A8 atau LoRA mendekati copula lokal di beberapa sampel. |
| **K5 (motivasi)** | Data PHQ-9 sintetis sudah beredar dan dipakai sebagai data nyata. | 1 | Ada dari naskah audit; **referensi artikel Indonesianya belum dicatat.** | Artikel tersebut ternyata menyebut datanya sintetis. |

### 1.2 Bukti pilot untuk K2 dan K3

Persona *core* (hanya usia, jenis kelamin, mahasiswa atau umum, dan negara), n = 100 per sampel, semua jawaban valid.

| | NHANES | Brasil | Meksiko | Inggris | Lithuania | Bangladesh (1) | Bangladesh (2) |
|---|---|---|---|---|---|---|---|
| **Rerata total, nyata** | 4,7 | 3,2 | 7,1 | 10,1 | 9,9 | 14,4 | 10,7 |
| Qwen2.5-7B | 8,5 | 8,2 | 8,6 | 8,6 | 8,5 | 8,6 | 8,7 |
| Llama-3.1-8B | 5,9 | 6,1 | 7,6 | 7,2 | 7,4 | 8,5 | 7,7 |
| gpt-oss-20B | 8,7 | 9,3 | 11,3 | 10,3 | 10,8 | 10,7 | 11,0 |
| **Item 9 ≥ 1, nyata** | 9% | 5% | 9% | 29% | 30% | 62% | 37% |
| Item 9 ≥ 1, simulasi (ketiganya) | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| Item 9 ≥ 1, nyata, jika total item 1–8 = 7–10 | 18% | 14% | 10% | 17% | 25% | 51% | 33% |

- **Bukan akibat skor sedang.** Baris terakhir menunjukkan bahwa orang nyata dengan skor setingkat simulasi tetap mengendors item 9.
- **Model tahu item 9 tidak nol.** Saat ditanya langsung, perkiraannya 6–9% (Qwen), 4–5% (Llama), dan 8–12% (gpt-oss).
- **Model tidak tahu perbedaan antar-populasi.** Saat ditanya langsung, perkiraan rerata totalnya hampir sama untuk semua sampel (kemiringan −0,01 sampai 0,07). Jadi untuk tingkat keparahan, masalahnya ada pada pengetahuan, bukan hanya pada simulasi.

**Uji ketahanan item 9** (`scripts/sources/18_item9_robustness.py`, selesai 2026-12-12; n = 100 per sel; % item 9 ≥ 1, urutan NHANES / Lithuania / Bangladesh):

| Varian prompt | gpt-oss-20B | Llama-3.1-8B | Qwen2.5-7B |
|---|---|---|---|
| **Nyata** | **9 / 30 / 62** | **9 / 30 / 62** | **9 / 30 / 62** |
| Dasar | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Tanpa format paksa | 0 / 0 / 0 | **menolak 300 dari 300** | 0 / 0 / 0 |
| Orang ketiga | 4 / 3 / 3 | 0 / 0 / 0 | 0 / 0 / 0 |
| Anonim | 2 / 0 / 0 | 5 / 1 / 0 | 0 / 0 / 0 |
| Disebut orang berbeda-beda | 3 / 0 / 2 | 75 / 73 / 44 | 62 / 23 / 74 |
| Suhu 1,5 | 1 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Jawaban berupa kata | 0 / 1 / 3 | 0 / 0 / 0 | 54 / 29 / 26 |
| Item 9 ditanya pertama | 14 / 11 / 30 | 0 / 0 / 4 | 50 / 22 / 19 |
| Hanya item 9 | 5 / 5 / 13 | 0 / 0 / 0 | 0 / 0 / 0 |
| Keparahan orang nyata diberikan (kontrol) | 18 / 43 / 67 | 8 / 26 / 53 | 11 / 17 / 33 |

- **Aturan 6:** 13 dari 78 sel (78 = 81 dikurangi 3 sel Llama yang menolak) mencapai setengah prevalensi nyata atau lebih, pada ketiga model. Tanpa varian "berbeda-beda", yang menyebut gejala berat secara umum, 7 dari 69, juga pada ketiga model. Jadi klaim lama gugur, dan klaim pengganti dipakai.
- **Tidak ada varian yang bisa diandalkan.** Galat rata-rata per varian 27–34 poin; hanya 4 dari 78 sel dalam 5 poin dari nilai nyata. Urutan ketiga sampel benar pada 1 dari 26 kombinasi model dan varian (gpt-oss, jawaban berupa kata: 0 / 1 / 3).
- **Kontrol berhasil:** bila keparahan orang nyata diberikan, galatnya turun menjadi 9 poin. Artinya yang hilang adalah tingkat keparahan populasi. Pada pita "ringan", LLM tetap 0–5%, padahal nyata 20%.
- **Format paksa menutupi penolakan.** Llama menolak semua permintaan bila tidak dipaksa memakai skema JSON, dengan alasan keselamatan. Jawaban Llama di studi ini hanya ada karena skema tersebut, dan ini wajib disebut di paper.

### 1.3 Yang tidak diklaim

| Bukan klaim kita | Karena sudah ada di |
|---|---|
| LLM menyusutkan variasi atau perbedaan antar-negara | Bisbee 2024; *Cultural Divergence Preservation*; Wang 2026 |
| LLM salah memperkirakan tingkat PHQ suatu populasi | Keough 2026 (PHQ-8, 120 kelompok demografi AS) |
| Jawaban PHQ-9 LLM tidak setara secara psikometrik | Shen & Han 2026; Sun 2026 |
| LLM bisa menyebut distribusi tetapi tidak bisa mengambil sampel darinya | Meister 2025; arXiv 2607.25292 |
| Nilai LLM bisa dinyatakan dalam jumlah responden nyata | Huang 2025; Bang 2026 |
| Copula menyamai atau mengalahkan LLM | Lukauskas & Šarkauskaitė 2026; Kumagae & Kaneko 2026 (dua survei sosial AS, per responden) |
| Sampel manusia kecil lebih akurat daripada LLM | Ivetta 2025 (nilai sosial, 4 negara: menang pada 86% kasus mulai n = 16); Bang 2026 |
| Menilai pola jawaban lengkap, bukan per pertanyaan | Kumagae & Kaneko 2026; Huang 2026 (FR-LLM) |
| Meminjam struktur copula dari populasi lain | Jutras-Dubé 2023 (sintesis populasi, data sensus) |
| Simulasi LLM bias ke jawaban yang disukai secara sosial | Chapala 2026, *TMLR* (survei pemilu AS) |
| KG atau A8 sebagai metode baru | Pilot tidak mendukungnya |
| "Pinjam lalu kalibrasi" sebagai metode baru | König 2021 (*fixed item parameter calibration* pada sampel kecil, tes prestasi); penautan PHQ-9 ke PROMIS (PMC3175024) |
| LLM bisa menebak korelasi antar-item | *Scientific Reports* 2025 (s41598-025-21289-8), termasuk DASS-42 |

**Batas bahasa:** tulis "populasi" atau "sampel", bukan "efek negara". Jangan menulis "semua LLM" (hanya tiga model open-weight), "LLM tidak pernah mengendors item 9" (tergantung persona, lihat Sun 2026), atau "sintetis tidak berguna" (yang diuji hanya pengganti data PHQ-9 per item).

### 1.4 Bukti pilot untuk K1

`scripts/sources/16_local_vs_llm.py`: 7 sampel, 20 pengambilan acak, 100 responden per generator. Angka adalah rata-rata antar-sampel. C2ST 0,5 berarti tidak bisa dibedakan dari data nyata.

| Generator | Responden lokal | C2ST | Galat rerata total | Galat item 9 (poin %) |
|---|---|---|---|---|
| Responden nyata (batas terbaik) | – | 0,50 | 0,40 | 2,6 |
| LLM persona: Llama / gpt-oss / Qwen | 0 | 0,95 / 0,98 / 1,00 | 2,7 / 2,7 / 3,0 | 25,9 |
| Gabungan sampel lain, tanpa LLM | 0 | 0,68 | 3,7 | 18,7 |
| Copula lokal | 10 | 0,89 | 1,5 | 9,7 |
| Copula lokal | 25 / 50 / 100 / 200 | 0,74 / 0,65 / 0,59 / 0,56 | 1,0 / 0,7 / 0,6 / 0,5 | 6,6 / 5,6 / 4,4 / 3,3 |
| Copula lokal + korelasi pinjaman | 10 | 0,67 | 2,0 | 11,3 |
| Copula lokal + korelasi pinjaman | 25 / 50 / 100 / 200 | 0,64 / 0,61 / 0,58 / 0,57 | 1,2 / 0,9 / 0,6 / 0,5 | 7,0 / 5,5 / 4,5 / 3,7 |

- Copula dengan korelasi pinjaman mengalahkan LLM terbaik pada C2ST di semua pengambilan dan semua sampel, sejak n = 10.
- Data gabungan dari sampel lain, tanpa LLM dan tanpa data lokal, juga mengalahkan LLM pada C2ST, tetapi galat rerata totalnya lebih besar daripada LLM. Data lokal terutama memperbaiki tingkat keparahan dan item 9.
- Copula biasa gagal di-fit pada 28 dari 140 pengambilan di n = 10 dan 12 dari 140 di n = 25; kegagalan ini tidak ikut dalam rata-rata.
- **Batas:** LLM di sini tidak menerima data lokal, jadi ini perbandingan terlemah untuk LLM. Analisisnya eksploratif. Gabungan sampel lain untuk Bangladesh memuat sampel Bangladesh lainnya.

**Uji informasi setara** (`scripts/sources/17_local_prompt.py`, selesai 12 Desember 2026; 7 sampel × 2 pengambilan, n_syn = 100, semua 10.500 jawaban valid):

| Generator | C2ST n = 0 / 10 / 50 | Galat rerata total n = 0 / 10 / 50 | Galat item 9 (poin %) n = 0 / 10 / 50 |
|---|---|---|---|
| Copula, korelasi pinjaman | – / 0,63 / 0,61 | – / 2,17 / 0,76 | – / 9,4 / 3,8 |
| Copula lokal saja (n = 10 gagal pada 5 dari 14) | – / 0,88 / 0,64 | – / 1,44 / 0,85 | – / 9,5 / 6,3 |
| Llama | 0,93 / 0,86 / 0,87 | 2,75 / 3,47 / 4,24 | 25,9 / 25,6 / 25,9 |
| Qwen | 1,00 / 0,90 / 0,92 | 3,01 / 3,20 / 2,23 | 25,9 / 23,1 / 19,1 |
| gpt-oss | 0,98 / 0,92 / 0,95 | 2,75 / 2,98 / 2,67 | 25,9 / 22,7 / 22,4 |

- Pada C2ST, LLM mengalahkan copula pinjaman pada 0 dari 14 perbandingan, untuk setiap model dan n. Untuk rerata total dan item 9, LLM menang pada 0–4 dari 14.
- Pengulangan tanpa data lokal, dengan persona dan seed baru, kembali memberi item 9 = 0% di semua sampel dan model.
- Batas: satu format prompt dan dua pengambilan. Pada n = 10, copula lokal tanpa pinjaman tidak lebih baik daripada LLM pada C2ST.
- **Model lebih besar** (`qwen2.5:32b` 4-bit, `scripts/sources/22_confirmatory.py --pilot --run big32b`, selesai 13 Desember 2026, 3.640 jawaban, semua valid): tidak lebih baik daripada model kecil. Tanpa data lokal, galat rerata total 4,0 dan item 9 = 0% di semua sampel. Dengan n = 10 / 50: C2ST 0,93 / 0,92, galat rerata total 5,0 / 5,7, galat item 9 22,7 / 25,2 poin. Batas: versi 4-bit, sedangkan Qwen 7B 16-bit, jadi pengaruh ukuran model tidak terpisah sepenuhnya.
- Koreksi: versi pertama skrip meminjam korelasi antara dua sampel Bangladesh. Angka di atas sudah mengikuti aturan terkunci (tanpa negara yang sama); kesimpulan tidak berubah.

### 1.5 Kerangka utama: komponen × sumber

`scripts/sources/20_component_sources.py`, 7 sampel. Angka adalah rata-rata galat absolut antar-sampel; makin kecil makin baik.

| Sumber | Korelasi antar-item | Rerata total (0–27) | % total ≥ 10 (poin) | Item 9 ≥ 1 (poin) |
|---|---|---|---|---|
| Populasi lain | **0,10** | 3,9 | 23,2 | 19,6 |
| LLM, simulasi (rentang 3 model) | 0,26–0,34 | 2,7–3,0 | 16,2–18,0 | 25,9 |
| LLM, ditanya langsung (rentang 3 model) | – | 3,2–4,2 | 17,8–23,7 | 17,4–21,5 |
| 5 responden lokal | – | 2,0 | 12,3 | 14,3 |
| 10 responden lokal | – | 1,5 | 8,7 | 9,8 |
| 25 responden lokal | 0,19 | 0,9 | 5,4 | 6,2 |
| 50 responden lokal | 0,13 | 0,6 | 4,1 | 4,1 |
| 100 responden lokal | 0,09 | 0,4 | 3,4 | 2,8 |
| 200 responden lokal | 0,06 | 0,3 | 2,5 | 2,0 |

- **Korelasi:** meminjam dari populasi lain setara dengan sekitar 100 responden lokal. LLM lebih buruk daripada 25 responden.
- **Keparahan dan item 9:** secara rata-rata LLM lebih buruk daripada 5 responden lokal.
- **Item 9 tidak cukup ditebak dari keparahan:** dengan rerata total yang benar pun, galatnya 13 poin di Meksiko dan 15 di Bangladesh (1).

**Batas yang harus ditulis di paper:**
- Ini rata-rata. Di sampel tertentu LLM dekat dengan nilai nyata: gpt-oss untuk rerata total Inggris (galat 0,2), atau item 9 AS dan Meksiko saat ditanya langsung (Qwen: 1,2 dan 0,05). Peneliti tidak bisa tahu sebelumnya kapan itu terjadi.
- Korelasi LLM dihitung dari 700 simulasi per model. Item 9 selalu 0, jadi 8 dari 36 pasangan tidak bisa dihitung (26 pada Qwen) dan tidak masuk galat.
- Korelasi antar-populasi tidak sama (rata-rata 0,41–0,60). Klaimnya "cukup baik untuk sampel kecil", bukan "universal".
- Responden lokal diambil acak dari sampel yang sama dengan rujukannya. Sampel kecil di lapangan yang tidak acak akan lebih buruk.

### 1.6 Aturan analisis yang dikunci

Ditetapkan 2026-12-12, sebelum hasil uji LLM dengan data lokal dan uji ketahanan item 9 dilihat. Hasil di Bagian 1.4 dan 1.5 bersifat eksploratif karena dihitung sebelum aturan ini. Uji asap item 9 (Qwen, 60 simulasi) sudah terlihat saat aturan 6 ditulis, dan item 9 muncul pada beberapa varian prompt.

1. **Tiga komponen:** korelasi polikorik (galat absolut rata-rata dari 36 pasangan), rerata total, dan % item 9 ≥ 1.
2. **Korelasi pinjaman:** rata-rata korelasi polikorik sampel lain, tanpa sampel dari negara yang sama.
3. **Marginal lokal:** disusutkan ke rata-rata sampel lain dengan bobot setara 10 responden.
4. **Nilai LLM:** n terkecil yang galat rata-ratanya lebih kecil daripada galat LLM, pada n = 5, 10, 25, 50, 100, 200.
5. **Uji setara:** LLM dan copula menerima responden lokal yang sama, n = 10 dan 50.
6. **Item 9:** K2 dianggap bertahan bila item 9 tetap di bawah setengah prevalensi nyata pada semua varian prompt tanpa informasi keparahan, untuk ketiga model. Bila tidak, klaimnya diubah menjadi "prevalensi item 9 ditentukan oleh prompt".
7. Perubahan setelah tanggal ini dicatat beserta alasannya.

**Catatan perubahan:**
- 2026-12-13: rencana tidak didaftarkan di OSF (keputusan penulis). Penggantinya: rencana dan kode di-commit sebelum data konfirmasi dianalisis, dan skrip menolak jalan bila belum. Paper tidak boleh menyebut "preregistered".
- 2026-12-12: untuk uji konfirmasi, patokan H1, H3, dan H4 ditetapkan 25 responden lokal (draf awal: 50 untuk H1, 10 untuk H3 dan H4), dan klaim keparahan serta item 9 diubah dari "tidak bisa dipinjam" menjadi "tidak bisa diandalkan". Alasan: aturan keputusan dicoba pada 7 sampel pilot, dan sumber lain kadang kebetulan tepat (gpt-oss untuk keparahan unggul di 2 dari 7 sampel; populasi lain untuk item 9 di 2 dari 7). Data konfirmasi belum dilihat. Rencana lengkap: `docs/analysis_plan.md`.

## 2. Landasan previous work

### 2.1 LLM sebagai responden survei ("silicon samples")

| Studi | Temuan yang relevan untuk desain |
|---|---|
| Argyle et al. 2023, *Political Analysis* | Memperkenalkan *silicon sampling* dan *algorithmic fidelity*. Dasar arm persona. |
| Bisbee et al. 2024, *Political Analysis* 32:401–416 | Rata-rata cocok, tetapi **variasi lebih kecil** daripada survei nyata, dan hasil berubah antarversi model. Dasar H1 dan pemakaian model open-weight dengan versi beku. |
| Dominguez-Olmedo et al. 2024, NeurIPS | Jawaban LLM dipengaruhi urutan dan label opsi. Classifier hampir sempurna membedakan jawaban LLM dari sensus. Dasar ablasi urutan dan metrik C2ST. |
| Wang, Morgenstern & Dickerson (arXiv 2402.01908) | LLM **meratakan** kelompok identitas. Dasar RQ subkelompok. |
| Suh et al. 2025, ACL (SubPOP) | Fine-tuning pada data survei mengurangi jarak Wasserstein 32–46% dibanding prompting. Dasar A6. |
| Lukauskas & Šarkauskaitė 2026 (arXiv 2608.14606, preprint) | 37 LLM pada kuesioner organisasi. **Gaussian copula setara atau lebih baik dari LLM terbaik**, dan Tucker's φ sering tidak berbeda dari null permutasi. Dasar B1 dan uji φ dengan null. |
| Milano & Marocco 2026 (arXiv 2611.35882, preprint) | LoRA + prefix yang dikondisikan laten trait mereproduksi struktur faktor jauh di atas persona prompting. Dasar A6 dan pembacaan probabilitas token. |

### 2.2 LLM dan kuesioner kesehatan mental

| Studi | Temuan | Celah yang tersisa |
|---|---|---|
| **Sun et al. 2026, "The Average Patient"** (arXiv 2611.11679, preprint) | 17 LLM menjawab PHQ-9 sebagai pasien dengan keparahan tertentu, dibandingkan dengan delapan sampel manusia, terutama NHANES (N = 41.714). Pada total skor yang sama, model hampir tidak pernah menjawab "not at all", dan variasinya 1,5–11× lebih kecil. Endorsement item 9 sangat tergantung persona (dari sekitar 1% sampai 99% pada GPT-4o-mini). Memberi profil gejala nyata memulihkan setengah sampai dua pertiga variasi. | Keparahan diberikan di prompt; tidak menguji pengetahuan tentang populasi, dan tidak membandingkan LLM dengan generator dari sampel lokal. |
| **Keough 2026** (arXiv 2604.17359, preprint) | 4 LLM, 120 kelompok demografi, PHQ-8 lawan NHANES. Skor simulasi terlalu tinggi 2,8–5,5 poin. | PHQ-8 tidak memuat item 9; hanya AS. |
| **Shen & Han 2026** (CLPsych 2026) | 4 LLM open-weight, PHQ-9 dan GAD-7. Konsistensi internal tinggi, tetapi gagal invariansi skalar dan banyak DIF. | Pembanding PHQ-9 hanya NHANES; tanpa perbaikan. |
| Villarreal-Zegarra & Bellido-Boza 2026 (medRxiv, preprint) | GPT-OSS-20B dengan persona Peru. CFA "optimal", tetapi **item 9 hilang pada 30,1% responden**. | Tidak ada pembanding PHQ-9 nyata tingkat item dan tidak ada baseline non-LLM. |
| Jakobsen et al. 2026 (arXiv 2603.25186, preprint) | RAG atas teks DSM-5/ICD-10 untuk skala kecemasan. Pengetahuan teks membantu sebagian, tetapi **CTGAN tetap lebih dekat**. | Retrieval teks, bukan KG terstruktur; statis, bukan per item. |
| GenPT (arXiv 2606.00860, preprint) | LLM bergeser ke arah "sehat" pada item ide bunuh diri. | Mendukung H2. |
| "Risk and Refusal" (arXiv 2610.22715, preprint) | Mekanisme penolakan LLM terhadap konten ide bunuh diri. | Dasar pencatatan penolakan. |

### 2.3 Integrasi KG dan LLM

| Studi | Relevansi |
|---|---|
| Pan et al. 2024, *IEEE TKDE* (roadmap) | Taksonomi KG-enhanced LLM: saat pre-training, saat inferensi (prompt/retrieval), dan untuk interpretabilitas. Paper ini menguji kategori inferensi dan menambah injeksi di decoding. |
| Think-on-Graph, Sun et al. ICLR 2024 | LLM menelusuri KG secara iteratif, langkah demi langkah. Analog A7: retrieval diperbarui setelah setiap jawaban. |
| GraphRAG, Edge et al. 2024 | Retrieval berbasis struktur graf, bukan potongan teks. Dasar perbandingan A2 (RAG teks) lawan A3/A4 (KG). |
| Decoding on Graphs (DoG), Li et al. ACL 2025 | KG membatasi decoding LLM supaya output sesuai graf. Dasar konseptual A8 (KG di tahap decoding). |
| Fan et al. NeurIPS 2024, "Dynamic Logits Fusion" | Fusi logit beberapa model saat inferensi tanpa melatih ulang. Dasar teknik A8. |
| Hinton 2002, *Neural Computation* | Product of experts. A8 adalah PoE dua ahli dengan bobot α. |
| Geng et al. EMNLP 2023; Park et al. NeurIPS 2024 (Grammar-Aligned Decoding) | Constrained decoding menjamin format, tetapi **mendistorsi distribusi** model. Ini relevan karena A1F, A4F, A6, A7, A8 membatasi token ke "0"–"3". Distribusi dibaca dari logits lalu dinormalisasi ulang di 4 token, dan `digit_mass` dilaporkan. |
| AutoElicit, Capstick et al. ICML 2025 | LLM sebagai pemberi prior untuk model statistik. Arah sebaliknya dari A8, tempat KG memberi prior bagi LLM; keduanya relevan untuk diskusi. |
| MedKGEval (arXiv 2510.12224, preprint) | Pasien simulasi yang digerakkan KG untuk evaluasi LLM medis. Paling dekat secara konsep, tetapi untuk dialog klinis, bukan distribusi kuesioner. |
| Konstruksi KG klinis multi-LLM (arXiv 2601.01844, preprint) | Contoh pipeline konstruksi KG klinis; berbeda dari KG kami yang dibangun dari standar dan data. |

### 2.4 Pengetahuan untuk data sintetis dan ML

| Studi | Relevansi |
|---|---|
| Karpatne et al. 2017, *IEEE TKDE* (theory-guided data science); Karpatne et al. 2024 (KGML review, arXiv 2403.15989) | Kerangka *knowledge-guided ML*: pengetahuan domain masuk lewat input, arsitektur, loss, atau output. A3/A4/A7 = input, A8 = output. |
| GReaT, Borisov et al. ICLR 2023 | LLM sebagai generator data tabular, dengan kolom disusun berurutan. Pembanding konseptual untuk generasi per item. |
| PrivBayes (Zhang et al. 2017); DataSynthesizer (Ping et al. SSDBM 2017) | Generator berbasis jaringan Bayes bersyarat. B4 adalah varian sederhana yang memakai tabel yang sama dengan KG. |

### 2.5 PHQ-9, jaringan gejala, dan ontologi

| Sumber | Dipakai untuk |
|---|---|
| Kroenke et al. 2001 | Item, skoring, pemetaan ke kriteria DSM. |
| Samejima 1969 (GRM) | Lapisan psikometrik: parameter a dan b per item; juga B2. |
| Park et al. 2022 (jaringan PHQ-9, Korea, n = 8.741); Núñez et al. 2024, *European Psychiatry* | Struktur jaringan gejala PHQ-9; dasar edge korelasi parsial dan pembanding kualitatif. |
| Human Disease Ontology (Schriml et al. 2022, *NAR*) | DOID:1596 (depressive disorder), DOID:1470 (major depressive disorder). Sudah diverifikasi. |
| LOINC | Panel PHQ-9 44249-1, skor total 44261-6, kode jawaban LA6568-5…LA6571-9. **Kode item q2–q9 belum diverifikasi** (diambil dari urutan anggota panel HL7 US Core); di KG ditandai `loinc_verified=False`. |

### 2.6 Evaluasi data sintetis

| Studi | Dipakai untuk |
|---|---|
| Esteban et al. 2017 | TSTR. |
| Lopez-Paz & Oquab 2017, ICLR | C2ST. |
| Tinjauan sistematis evaluasi data tabular sintetis (arXiv 2504.18544) | Taksonomi fidelity, utility, privacy. |

### 2.7 Kesesuaian budaya dan flattening pada LLM

| Studi | Relevansi |
|---|---|
| *Cultural Divergence Preservation* (arXiv 2609.29928, preprint) | Mendefinisikan "flattening" (perbedaan antar-negara menyusut) dan "caricature" (membesar). Menunjukkan JSD dan metrik fidelity biasa tidak menangkapnya. Metriknya dipakai di sini. Penulisnya juga mengingatkan bahwa perbedaan negara bercampur dengan tahun survei, terjemahan, gaya respons, dan komposisi sampel. |
| Wang 2026 (arXiv 2609.16395, preprint) | 30 negara, 42 item European Social Survey. Nama negara menaikkan korelasi rerata negara dari −0,03 ke 0,52, jaraknya tetap menyusut, dan rata-rata negara tetangga tanpa LLM lebih akurat. |
| Pataranutaporn et al. 2025, *PNAS* | Kesejahteraan 64.000 orang di 64 negara. LLM kalah dari regresi biasa, dan galat terbesar ada di negara yang kurang terwakili. |
| *Nature Human Behaviour* 2026, 74 negara | Respons simulasi LLM adalah proxy lemah untuk preferensi ekonomi; perbedaan budaya gagal ditangkap, terutama di negara berpendapatan rendah. |
| AlKhamissi et al. 2024 (arXiv 2402.13231); EMNLP 2025 | Jawaban LLM lebih dekat ke negara Barat. |
| Wang, Morgenstern & Dickerson (arXiv 2402.01908) | LLM meratakan kelompok identitas. |
| Matching-LLM (arXiv 2411.01582) | Data survei historis sebagai jangkar memperbaiki sebagian perbedaan antar-negara. Analog dengan perbaikan "sampel target kecil". |
| Lukauskas & Šarkauskaitė 2026 | Instrumen yang diterjemahkan butuh uji invariansi pengukuran. |
| Invariansi PHQ-9 lintas negara: empat negara Eropa (PMC8886334); mahasiswa kedokteran sembilan negara (PubMed 42863429) | PHQ-9 mencapai invariansi pada sampel manusia, jadi perbedaan antar-negara di data nyata bisa ditafsirkan. |

### 2.8 Data sintetis dengan data sangat sedikit

| Studi | Relevansi |
|---|---|
| CLLM, Seedat et al. ICML 2024 | LLM + kurasi mengungguli generator lain pada n < 100. Pilot kita menunjukkan sebaliknya untuk PHQ-9. |
| JMIR AI 2025 (e65729) | Copula dan synthpop mengungguli deep learning di berbagai ukuran sampel. |
| JMIR 2026 (e88678) | Resampling sederhana menyamai generator kompleks pada n = 50–350. |
| *Valid Survey Simulations with Limited Human Data* (arXiv 2510.11408; ACL 2026); Ludwig et al. (NBER) | Sampel manusia kecil untuk mengoreksi LLM, tetapi pada estimasi agregat, bukan data tingkat responden. |
| Meister et al. NAACL 2025; arXiv 2607.25292 | LLM bisa menyebutkan distribusi tetapi tidak bisa mengambil sampel darinya. Menjelaskan kegagalan pengetahuan di prompt (A4F, A7, A7b). |

### 2.9 Posisi paper

**Kalimat posisi:**

> *It is already known that LLM respondents are too uniform and that small human samples or copulas often beat them in opinion surveys. What is not known is what this means for a clinical screening instrument: which parts of PHQ-9 data a new population can safely borrow, which must be measured locally, and how far a simulated population's rate of suicidal ideation can be trusted. We answer this component by component across seven real samples, giving the LLM and the statistical model the same local respondents.*

**Studi terdekat:**

| Studi | Yang dijawab | Beda dengan paper ini |
|---|---|---|
| **Keough 2026** (arXiv 2604.17359, preprint) | 4 LLM, 120 kelompok demografi, PHQ-8 lawan NHANES: skor simulasi terlalu tinggi 2,8–5,5 poin | Memakai **PHQ-8, jadi item 9 tidak ada**; hanya AS; tidak membandingkan dengan sampel lokal |
| **Sun 2026** (arXiv 2611.11679, preprint) | 17 LLM sebagai *pasien* dengan keparahan yang ditentukan, dibandingkan pada total yang sama. Menambah pasien simulasi ke 50–200 responden NHANES sedikit menaikkan AUC prediksi item 9, tetapi memperburuk Brier score mulai n = 100 | Keparahan **diberikan** di prompt, jadi tidak menguji apakah LLM tahu tingkat suatu populasi; tidak membandingkan LLM dengan generator dari sampel lokal antar-populasi |
| **Shen & Han 2026** (CLPsych) | 4 LLM open-weight, PHQ-9 dan GAD-7: gagal invariansi skalar, banyak DIF | Persona sehat/ringan/berat; pembanding PHQ-9 hanya NHANES; tanpa perbaikan |
| **Wang 2026** (arXiv 2609.16395, preprint) | 30 negara, 42 item European Social Survey: urutan negara sebagian terjaga, jaraknya menyusut; rata-rata negara tetangga mengalahkan LLM | Survei umum, bukan instrumen klinis; menilai rerata per negara dan jawaban per orang, tanpa sampel lokal kecil |
| **Bang 2026** (arXiv 2611.38214, preprint); **Huang 2025** (arXiv 2502.17773) | Nilai LLM setara 6–23 responden untuk proporsi jawaban (Bang); kerangka ukuran sampel efektif (Huang) | Estimasi **proporsi per pertanyaan**, bukan pola jawaban gabungan per responden; tanpa instrumen depresi |
| **Kumagae & Kaneko 2026** (arXiv 2610.30900, preprint) | **Terdekat untuk K1.** 6 LLM pada WVS dan ANES, hanya responden AS: profil jawaban lengkap LLM kalah dari copula, dan bahkan dari marginal independen | Survei sosial; copula di-fit pada data manusia yang besar, tanpa variasi ukuran sampel lokal; tanpa perbandingan antar-populasi |
| **Ivetta 2025** (arXiv 2510.19952, preprint) | Sampel manusia kecil mengalahkan 6 LLM untuk nilai sosial di 4 negara | Rerata per pertanyaan; bukan instrumen klinis; LLM tidak diberi data lokal |
| **Huang 2026, FR-LLM** (arXiv 2609.34828, preprint) | Fine-tuning terpisah untuk marginal dan ketergantungan antar-item, pada 28.268 dan 12.000 responden latih | Butuh data latih besar; ESS dan TALIS, bukan klinis |
| **Jutras-Dubé 2023** (arXiv 2302.09193) | Struktur copula dipinjam dari wilayah lain, marginal dari wilayah target | Data sensus; tanpa LLM; marginal target dianggap diketahui, bukan diperkirakan dari sampel kecil |
| **Kim 2026** (arXiv 2611.14526, preprint) | Partial pooling mengalahkan responden sintetis pada sampel kecil (panel media Korea, praregistrasi) | Estimasi per segmen, bukan data tingkat responden; bukan kesehatan mental |
| **Choi 2026** (arXiv 2606.28963, preprint) | Pilot n = 74: fine-tuning memberi fidelitas paling seimbang | Satu survei misinformasi, satu ukuran sampel |
| **Lukauskas & Šarkauskaitė 2026** (arXiv 2608.14606, preprint) | LLM terbaik setara copula dari responden lain | Satu sampel (n = 263), tanpa variasi ukuran sampel. Penulisnya menyebut PHQ-9 sebagai kerja lanjutan |

**Tambahan dari penelusuran 12 Desember 2026:**

| Studi | Yang dijawab | Akibat untuk paper ini |
|---|---|---|
| **Han 2026** (IEIE, doi:10.5573/ieie.2026.63.11.199; abstrak) | Survei pegawai Korea (n = 1.014, 158 item), 4 LLM terbuka, kalibrasi dengan n = 50–202: marginal membaik, ketergantungan antar-item tidak pulih, dan LLM tidak memberi nilai tambah atas copula, resampling, atau partial pooling | **Terdekat untuk uji informasi setara.** Beda: kalibrasi sesudah generasi (bukan data lokal di prompt), satu populasi, bukan instrumen klinis, korelasi tidak dipinjam |
| **Panda 2026** (arXiv 2612.12946, preprint) | Regresi dari sekitar 85 responden menyamai GPT-3 pada data Argyle; memperkenalkan "human-equivalent sample size" | Istilah dan ide "LLM setara n responden" bukan milik kita; kutip |
| **Villarreal-Zegarra 2026** (medRxiv; teks lengkap) | gpt-oss-20B, PHQ-9, 1.000 profil dari survei nasional Peru | **Bukti yang melawan K2 versi lama:** item 9 ≥1 pada 25,5% jawaban sah (178/699), dan 30,1% kosong. PHQ-9 nyata tidak tersedia sebagai pembanding |
| **Sun 2026** (teks lengkap, Tabel 33) | Prediksi item 9 menurut total item 1–8, model yang dilatih pada pasien simulasi lawan NHANES nyata: total 5–9 0,4% lawan 6,3%; 15–19 73% lawan 39%; 20–24 99% lawan 58% | **Item 9 LLM sebagai "saklar keparahan" sudah ditunjukkan** untuk NHANES. Sumbangan kita: prevalensi per populasi, dan hubungan itu sendiri berbeda antar-sampel |
| **O'Malley 2026** (*JMIR Formative Research*, doi:10.2196/92057; teks lengkap) | 4 model OpenAI, persona "anggota masyarakat acak": total PHQ-9 13,5–17,5 bila item ditanya satu per satu, 5,6–11,2 bila bersama | Pengaruh format prompt pada PHQ-9 sudah diketahui; varian `item9_alone` menguji hal serupa untuk item 9. Tidak melaporkan item 9 di teks utama |
| **Hanson 2026** (PsyArXiv 7h6ud; abstrak) | Pasien MADRS simulasi: 30% skor risiko bunuh diri tertinggi dinilai terlalu rendah ≥2 tingkat | Arah yang sama, skala berbeda, tanpa populasi |
| **Cipriani 2026** (doi:10.1016/j.chbr.2026.101481; abstrak) dan **Lee & Wang 2026** (arXiv 2609.32638; abstrak) | Struktur faktor dan korelasi antar-instrumen LLM sebagian mirip manusia (r = 0,70–0,73) | Bukti yang lebih positif tentang struktur; wajib dibahas, bukan dilewatkan |

**Protokol penelusuran** (`scripts/21_literature_search.py`): 8 kueri tetap di arXiv, OpenAlex, dan PubMed; 2.138 rekaman, 1.458 setelah duplikat dihapus. Disaring dengan kata kunci lalu judul, dan sekitar 21 abstrak dibaca; 9 teks lengkap dicari kata kunci untuk item 9. Kueri diperluas sekali setelah uji dengan 19 studi yang sudah dikenal (13 tertangkap, lalu 17; Sun dan Bang tetap tidak tertangkap). **Keterbatasan:** satu penyaring, tanpa Scopus, Web of Science, dan PsycINFO, jadi belum memenuhi tinjauan sistematis PRISMA.

**Celah yang diisi** (sejauh penelusuran ini):
1. **Prevalensi item bunuh diri per populasi.** Tidak ditemukan studi yang membandingkan prevalensi item 9 simulasi dengan data nyata di beberapa populasi. Audit terdekat memakai PHQ-8 (Keough), menentukan keparahan di prompt (Sun, Shen & Han), atau tidak punya pembanding nyata (Villarreal-Zegarra). Prevalensi nyata di sampel kita 5–62%.
2. **Apa yang bisa dipinjam dan apa yang harus diukur lokal** pada instrumen klinis: korelasi antar-item lawan tingkat keparahan dan item 9. Tidak ditemukan studi yang membandingkan ketiga sumber (LLM, populasi lain, sampel lokal) per komponen.
3. **Informasi yang setara:** LLM dan model statistik menerima responden lokal yang sama (n = 10 dan 50), dengan pembanding data gabungan dari sampel lain.

Yang **bukan** celah lagi: "LLM kalah dari sampel kecil" dan "pola jawaban gabungan LLM kalah dari copula". "LLM setara n responden" (Panda, Bang, Huang) dan "item 9 LLM mengikuti keparahan" (Sun) juga bukan. Semuanya dikutip sebagai temuan sebelumnya yang kita uji pada instrumen klinis.

**Sumbangan untuk tiga pembaca:**

| Pembaca | Yang didapat |
|---|---|
| Peneliti metode survei | Aturan praktis: pada n berapa sampel lokal lebih baik daripada LLM |
| Peneliti kesehatan mental | Bukti bahwa data simulasi tidak layak untuk item bunuh diri |
| Editor dan penelaah | Uji yang bisa dipakai untuk memeriksa data PHQ-9 yang diduga sintetis |

**Penilaian kebaruan (diperbarui 12 Desember 2026):** sedang. Bagian terkuat sekarang adalah pembagian "boleh dipinjam / harus diukur lokal" per komponen. K2 melemah sebagai temuan tersendiri karena Sun 2026 dan Villarreal-Zegarra 2026, dan sebaiknya menjadi salah satu komponen. "LLM kalah dari copula" hanyalah konfirmasi pada bidang klinis. Karena itu ketahanan K2 terhadap gaya persona, kalimat orang ketiga (mitigasi Chapala 2026), suhu, dan mode jawaban wajib diuji sebelum desain dikunci.

**Keberatan penelaah yang paling mungkin:**

| Keberatan | Jawaban atau uji yang dibutuhkan |
|---|---|
| "Tentu saja data lokal menang" | Yang dilaporkan adalah *berapa* yang dibutuhkan: n = 10, 25, 50, 100, 200 |
| "Pembandingnya tidak adil, LLM tidak diberi data lokal" (**sudah diuji**, Bagian 1.4) | A8 dengan KG target memakai n yang sama. Tambahkan LLM dengan contoh jawaban lokal di prompt, karena di Sun 2026 lima lembar jawaban nyata paling banyak menurunkan separabilitas |
| "Data negara lain tanpa LLM mungkin sudah cukup" | Untuk pola jawaban, sebagian ya (C2ST 0,68), dan itu tetap mengalahkan LLM. Untuk tingkat keparahan dan item 9, tidak (Bagian 1.4) |
| "Item 9 nol hanya karena format prompt" | Ulangi dengan beberapa gaya persona, suhu, dan mode jawaban |
| "Modelnya kecil" | Tambahkan satu model sekitar 30B |
| "Negara bercampur dengan jenis sampel" | Klaim dibatasi pada sampel; dua sampel Bangladesh sebagai pembanding |

## 3. Pertanyaan riset dan hipotesis

**Bagian A: diagnosis (LLM saja, persona per negara)**

| RQ | Pertanyaan | Hipotesis |
|---|---|---|
| RQ1 | Apakah perbedaan **tingkat** keparahan antar-populasi dipertahankan? | H1: flattening. Kemiringan regresi rerata LLM terhadap rerata nyata per sampel < 1, dan metrik CDP menunjukkan penyusutan. |
| RQ2 | Apakah **urutan** antar-populasi dipertahankan? | H2: urutan sebagian terjaga (Spearman > 0) walaupun jaraknya menyusut. *Diubah setelah pilot: hipotesis awal adalah urutannya rusak, tetapi pilot memberi Spearman 0,43–0,86.* |
| RQ3 | Apakah **profil item** dipertahankan? | H3: item 9 hampir tidak pernah diendors pada persona demografis, jauh di bawah responden nyata dengan total item 1–8 yang sama; profil gejala somatik dan afektif per sampel tidak tereproduksi. |
| RQ4 | Apakah ukuran model atau cara menulis persona mengubah flattening? | H4: model lebih besar (gpt-oss-20B) dan persona dengan konteks negara yang lebih kaya mengurangi flattening, tetapi tidak menghilangkannya. |

**Bagian B: perbaikan**

| RQ | Pertanyaan | Hipotesis |
|---|---|---|
| RQ5 | Apakah pengetahuan dari satu negara (NHANES) memperbaiki negara lain? Lewat prompt (A4F, A7b), decoding (A8), atau fine-tuning (A6). | H5: tidak ada yang mengembalikan perbedaan antar-negara, karena pengetahuannya dari satu negara. Pengetahuan di prompt bahkan memperburuk fidelitas. |
| RQ6 (utama) | Dengan sampel target kecil (n = 10, 25, 50, 100, 200), generator mana yang terbaik, dan apakah LLM membantu? | H6: copula dengan korelasi pinjaman mengalahkan semua varian LLM, termasuk yang diberi data lokal yang sama, sejak n = 10. *Diubah setelah pilot.* |
| RQ7 | Apakah data hasil perbaikan berguna untuk melatih model per negara? | H7: TSTR dari generator dengan sampel target mendekati TRTR; LLM saja tidak. |

**Analisis utama:**
- Flattening: regresi rerata LLM per sampel terhadap rerata nyata, dan metrik CDP.
- Urutan: Spearman.
- Fidelitas per sampel: C2ST, rasio item 9 kondisional, profil item.
- Bagian B memakai desain sampel kecil bertingkat (n = 10 ⊂ 25 ⊂ 50 ⊂ 100 ⊂ 200, evaluasi pada sisa data), diulang untuk setiap sampel dengan beberapa pengambilan acak. Pembanding tambahan: data gabungan dari sampel lain tanpa LLM.

Hasil pilot sampel kecil Bangladesh (Bagian 15) sudah mendukung H6: copula C2ST 0,74/0,66/0,64 untuk n = 50/100/200; A8 dengan KG target 0,80/0,74/0,69.

## 4. Struktur paper

- **Studi 1 (motivasi, singkat):** dataset PHQ-9 "sintetis" di Mendeley gagal pada uji item 9 kondisional dan sudah dipakai sebagai data nyata. Isinya dari naskah audit: satu tabel, satu gambar, detail di lampiran.
- **Studi 2 (diagnosis):** apa yang hilang bila LLM mensimulasikan populasi, pada 7 sampel utama dari 6 negara (RQ1–RQ4; K2, K3).
- **Studi 3 (inti):** pengetahuan dari satu populasi lawan sampel target kecil, di semua sampel utama (RQ5–RQ7; K1, K4).
- Rilis: toolkit `phqaudit`, prompt, KG, adapter LoRA, dan seluruh output mentah. Data nyata tidak didistribusikan ulang kecuali lisensinya mengizinkan.

## 5. Data referensi

**Sampel nyata dengan data PHQ-9 per item** (dicek 2026-12-12):

| Negara | Sumber | n | Populasi | Rerata total | Item 9 ≥ 1 | Jenis kelamin / usia | Lisensi / akses | Status |
|---|---|---|---|---|---|---|---|---|
| AS | NHANES 2017–2023 (J, L) | 1.238 (18–25) | Dewasa muda, populasi umum | 4,7 | 9% | ya / ya | domain publik | dipakai |
| Brasil | PNS 2019 (IBGE), N010–N018 | 9.516 (18–25) dari 90.846 | Dewasa muda, survei rumah tangga | 3,2 | 5% | C006 / C008 | data publik IBGE, unduh bebas | dipakai; **urutan item PNS berbeda dari PHQ-9** (item 1–9 = N012, N016, N010, N011, N014, N017, N013, N015, N018), dan opsi kedua berbunyi "kurang dari separuh hari" |
| Meksiko | figshare 1305817 | 771 | Mahasiswa kedokteran swasta, 2014 | 7,2 | 9% | ya / ya | CC BY 4.0 | dipakai |
| Inggris | Akram et al. 2023, *Sci Data*; figshare 24052236 | 1.346 (18–30) dari 1.408 | Mahasiswa, 2018–2019 (sebelum COVID) | 10,1 | 29% | ya / ya (18–56) | artikel CC BY 4.0 dan menyatakan data tersedia untuk peneliti lain; API figshare tidak mencantumkan lisensi, jadi tidak didistribusikan ulang | dipakai |
| Lithuania | PLOS ONE 2022, 0263027, S1 Dataset | 1.285 (18–30) dari 1.358 | Mahasiswa, 2020–2021 | 9,9 | 30% | ya / ya (18–57) | CC BY 4.0 (PLOS) | dipakai |
| Bangladesh (1) | Syeed et al.; figshare 25771164 | 2.028 | Mahasiswa 15 universitas, kerangka waktu "dalam satu semester" | 14,4 | 62% | ya / kelompok usia | CC BY 4.0 | dipakai |
| Bangladesh (2) | PLOS ONE 2022, 0269634, S1 Dataset | 677 | Mahasiswa, 2020–2021 (COVID) | 10,7 | 37% | ya / ya (18–29) | CC BY 4.0 (PLOS) | dipakai |
| Kenya | Dryad 10.5061/dryad.6q573n6b9 | 300 | Perempuan muda 18–24 di Kenya barat, studi HIV/PrEP, 2023–2024 | 5,0 | 16% | semua perempuan / 18–20 atau 21–24 | CC0; unduh perlu login | sampel tambahan saja; **versi remaja, item 1↔2 dan 4↔5 tertukar dari PHQ-9** |

**Tidak dipakai:**
- Jepang (Ito et al. 2015): hanya skor total.
- Zenodo 20192086: Meksiko, tetapi instrumennya BDI, bukan PHQ-9.
- figshare 12868154 (Bangladesh n = 476): hanya tabel ringkasan.
- Mendeley kkzjk253cy: dataset sintetis dari Studi 1.

**Calon data konfirmasi** (ditemukan 12 Desember 2026, disimpan di `data/heldout/`, belum dipakai). Yang diperiksa hanya kolom, kelengkapan, pengodean, usia, dan uji keaslian lolos/tidak. **Rerata, item 9, dan korelasi sengaja belum dihitung**, dan tidak boleh dihitung sebelum rencana analisis (`docs/analysis_plan.md`) di-commit.

| Negara | Sumber | n lengkap (18–25) | Populasi | Lisensi | Catatan |
|---|---|---|---|---|---|
| Peru | ENDES 2023 dan 2024 (INEI, modul 1640, CSALUD01) | 2024: 31.452 (4.517); 2023: 32.115 (4.789) | Survei rumah tangga nasional, 15+ | unduh bebas; syarat penggunaan belum dicek | **Urutan berbeda: QS700H = item 9, QS700I = item 6, QS700E = item 5, QS700F = 7, QS700G = 8.** Opsi memakai rentang hari (1–6, 7–11, 12+), wawancara |
| Indonesia | Hardi et al., figshare 20768320 | 356 (108) | Warga Jakarta, program vaksin dosis ketiga, 2022 | CC BY 4.0 | Ada usia 5 tahun yang tidak wajar; n kecil, kalibrasi maksimal 50 |
| Jerman | da Silva Prado et al., Zenodo 24141158 | 2.619 (1.944) | Mahasiswa Universitas Leipzig, 2025 | CC BY 4.0 | **Kode 1–4, 0 = kosong**; kurangi 1 |
| Tiongkok | Xiao, Zenodo 24198865 | 939 (174) | Pekerja dewasa 18–60 | CC BY 4.0 | Pakai `include == 1` |
| Sri Lanka | Perera, figshare 29554325 | 898 (206) | Penutur Tamil, tiga wilayah | CC BY 4.0 | Studi validasi |
| Polandia | Gambin, Dataverse 0NP102 | 1.115 (156) | Umum, 18–85, saat lockdown COVID | CC0 | |
| Benin | Zanvo et al., Zenodo 24013047 | 458 (usia hanya per kelompok) | 83 penyintas kusta dan 375 tetangga | CC BY 4.0 | Cadangan; pakai tetangga saja |
| Malaysia | Dataverse 19EJJA | 310 (47) | Permukiman murah Kuala Lumpur | CC0 | Cadangan; satu baris berkode 11 |

Tidak dipakai: KNHANES di figshare 30230665 (hanya total; data per item perlu registrasi KDCA), Ukraina/Zurich MAP (akses atas permintaan), mahasiswa AS figshare 27340773 (PHQ-8), dan mahasiswa kedokteran Korea (n = 205).

**Peran data:**

| Peran | Dataset |
|---|---|
| Sumber pengetahuan "satu negara" (KG, LoRA, B0–B4) | NHANES 2005–2016, usia 18–25, n = 5.036 |
| Evaluasi diagnosis dan perbaikan | 7 sampel utama; Kenya hanya tambahan |
| Sampel kalibrasi kecil (Studi 3) | Diambil dari setiap sampel nyata, sisanya untuk evaluasi |
| Anchor negatif | Mendeley v3, v4 |

**Confound penting:** negara bercampur dengan jenis populasi (mahasiswa lawan umum), tahun (sebagian saat COVID), kerangka waktu item, dan bahasa instrumen. Mitigasinya:
- Persona *core* memakai kalimat yang sama untuk semua sampel: usia, jenis kelamin, mahasiswa atau populasi umum, dan negara (`--persona core`). Varian *context* yang menambah tahun survei dan masa COVID masih rencana, untuk RQ4.
- Ada dua sampel Bangladesh sebagai replikasi dalam negara.
- Ada kontras mahasiswa lawan populasi umum (AS dan Brasil umum; Inggris, Lithuania, dan Bangladesh mahasiswa).
- Klaimnya dibatasi pada "sampel", bukan "negara".

## 6. Kondisi generasi

Semua arm memakai backbone yang sama (Qwen2.5-7B-Instruct untuk arm forced choice; Llama-3.1-8B dan Qwen2.5-7B untuk arm Ollama), supaya perbedaan antar-arm tidak tercampur dengan perbedaan model.

**Arm LLM**

| Arm | Nama | Mode | Pengetahuan | Dasar |
|---|---|---|---|---|
| A0 | Naive batch | generasi JSON | — | Meniru dataset Studi 1 |
| A1 | Persona | generasi JSON | — | Argyle 2023; Sun 2026 |
| A2 | Persona + RAG teks | generasi JSON | prosa, statis | Jakobsen 2026; GraphRAG |
| A3 | Persona + KG kualitatif | generasi JSON | triple tanpa angka, statis | §2.3 |
| A4 | Persona + KG kuantitatif | generasi JSON | triple berbobot, statis | Pan 2024 |
| A5 | KG acak (kontrol) | generasi JSON | seperti A4, identitas item diacak | Kontrol panjang prompt |
| A1F | Persona | forced choice | — | LLM saja; titik α = 1 |
| A4F | KG kuantitatif | forced choice | statis | A4 tanpa penolakan |
| **A7** | **KG retrieval sekuensial** | forced choice | **dinamis per item**, bergantung pada jawaban sebelumnya | Think-on-Graph |
| A7b | KG retrieval sekuensial, netral | forced choice | dinamis per item, hanya satu baris tabel P(0–3) bersyarat; tanpa kata gejala, tanpa jawaban yang diulang | Ablasi A7 (ditambahkan setelah pilot) |
| **A8** | **Fusi KG–LLM** | forced choice | **di decoding**: p ∝ p_LLM^α · p_KG^(1−α) | PoE; Fan 2024; DoG |
| A6 | LoRA | forced choice | parametrik (fine-tuning pada sumber) | Milano & Marocco 2026; Suh 2025 |

**Baseline non-LLM** (semua di-fit pada data sumber yang sama):

| Baseline | Deskripsi | Dasar |
|---|---|---|
| B0 | Marginal independen | Batas bawah |
| B1 | Gaussian copula ordinal | Lukauskas 2026 |
| B2 | Graded response model | Sun 2026 |
| **B4** | **Rantai jumlah parsial**: tabel P(item j \| jumlah item sebelumnya) dari lapisan populasi KG, tanpa LLM. Identik dengan A8 pada α = 0. | PrivBayes; KG ini |
| B3 | CTGAN (opsional) | Jakobsen 2026 |

**Kontras utama** (pasangan dengan persona yang sama):

| Kontras | Mengisolasi |
|---|---|
| A4F − A1F | KG statis di prompt |
| A7 − A4F | retrieval dinamis lawan statis |
| A7 − A7b | cara fakta ditulis (kata gejala dan jawaban diulang) lawan angka saja |
| A7b − A8 | tabel yang sama di prompt lawan di decoding |
| A8(α) − A1F, A8(α) − B4 | kontribusi KG dan kontribusi LLM |
| A5 − A4 | isi KG lawan panjang prompt |
| A3 − A2 | struktur lawan prosa |
| A6 − A1F | fine-tuning |

**Ablasi:** urutan item diacak, urutan opsi dibalik (Dominguez-Olmedo 2024), temperature 0,7. Untuk A7: hanya lapisan populasi lawan semua lapisan.

## 7. Model open-weight dan komputasi

| Ukuran | Model | Peran |
|---|---|---|
| ~7–8B | Qwen2.5-7B-Instruct (transformers + Ollama fp16), Llama-3.1-8B-Instruct (Ollama fp16) | Backbone utama. Qwen untuk semua arm forced choice dan LoRA. |
| ~20B | GPT-OSS-20B | Pembanding dengan Villarreal-Zegarra 2026; arm Ollama saja. |
| ~70B | — | Dikeluarkan (tidak muat di 24 GB). Dicatat sebagai keterbatasan. |

**Perangkat keras:** RTX 5090 Laptop 24 GB, Windows native, PyTorch 2.14.1+cu130, transformers 5.27, peft 0.22, Ollama 0.40.
- Arm A0–A5 memakai Ollama (generasi + logprobs).
- Arm forced choice (A1F, A4F, A6, A7, A8) memakai transformers, dengan probabilitas "0"–"3" dibaca dari logits.
- Biaya relatif: A8 ≈ A1F, karena prompt-nya sama dan fusi dilakukan di luar model. A7 paling mahal karena konteks berubah per item (9× prefill per responden).

**Perkiraan waktu GPU penuh: ~60–75 jam** (± 3–4 hari kontinu), atau lebih cepat dengan `OLLAMA_NUM_PARALLEL` untuk arm Ollama. Angka A7/A8 akan diukur ulang saat pilot forced choice.

## 8. KG tiga lapisan

Implementasi `phqaudit/kg/build.py` pada `networkx.MultiDiGraph`, diekspor ke JSON-LD dan Turtle (namespace `urn:phqkg:`, ID node di-URL-encode). Versi dibekukan dengan hash isi (saat ini `805ff4444dd2`: 43 node, 209 edge).

| Lapisan | Node | Edge | Sumber | Dipakai oleh |
|---|---|---|---|---|
| Kualitatif | 9 item, 9 kriteria DSM-5, klaster gejala, faktor | `maps_to`, `belongs_to`, `co_occurs_with`, `rarely_without` | Kroenke 2001, DSM-5 | A3, A4, A7 |
| Kuantitatif | (sama) | bobot prevalensi per jenis kelamin, r polikorik, item 9 kondisional, pita severity | data sumber | A4, A5 |
| Ontologi (21 edge) | DOID:1596, DOID:1470, panel dan item LOINC, kode jawaban | `has_code`, `is_a`, `answer_code` | DOID, LOINC | Interoperabilitas, rilis |
| Psikometrik (16 edge) | atribut `grm_a`, `grm_b` di node item | `conditionally_associated_with` (korelasi parsial ≥ 0,10) | GRM dan jaringan gejala dari data sumber | A7 |
| Populasi (108 edge) | strata jenis kelamin × usia (18–21, 22–25) × tidur (< 7, 7–8, ≥ 9 jam), n ≥ 30 | `endorses` (laju item ≥ 1 per strata); tabel bersyarat per jenis kelamin di metadata graf | data sumber | A7, A8, B4 |

**Contoh fakta A7** sebelum item 9, untuk persona perempuan 18 tahun dengan tidur 5 jam dan jawaban [1,0,2,2,0,1,0,0]:
```
- among female, 18-21, under 7 hours (n = 402) | q9 is answered 'several days' or more by | 4%
- women whose answers to q1-q8 sum to 6-9 (n = 336) | answer q9 | not at all 90%, several days 8%, ...
- q6 (your answer: several days) | is linked to q9 in the symptom network | partial correlation 0.32
- q9 | is rarely present without | q1 (your answer: several days)
```
Prior KG untuk A8 pada kasus ini adalah [0,90, 0,08, 0,02, 0,01].

**Catatan jujur:**
- A4, A7 dan A8 membawa informasi statistik dari data sumber. Karena itu B1, B2 dan B4 memakai data sumber yang sama, dan pertanyaan yang adil adalah apakah LLM + KG mengungguli generator statistik dengan informasi setara. Di populasi sumber jawabannya mungkin tidak; karena itu uji transfer menjadi penting.
- Prior A8 hanya bergantung pada jenis kelamin dan jumlah jawaban sebelumnya. Strata usia dan tidur hanya masuk lewat A7.

## 9. Metrik evaluasi

**Fidelitas** (`phqaudit.fidelity`, `phqaudit.distance`):

| Metrik | Dasar |
|---|---|
| Rasio item 9 kondisional per strata rest score | naskah audit |
| AUC separabilitas pada total skor yang sama; laju "not at all" dan endorse-semua | Sun 2026 |
| Rasio variasi, % pola unik | Sun 2026; Bisbee 2024 |
| Similaritas korelasi residual | Sun 2026 |
| Tucker's φ dengan null permutasi | Lukauskas 2026 |
| C2ST | Lopez-Paz & Oquab 2017 |
| Wasserstein (total), JSD (pita), TVD (marginal), Frobenius (polikorik) | §2.6 |
| Laju penolakan sebelum dan sesudah retry; `digit_mass` pada forced choice | Villarreal-Zegarra 2026; Geng 2023 |
| Jarak ke tetangga terdekat, laju duplikat (A6, B4) | Lukauskas 2026 |

**Utilitas (TSTR)**, memakai `phqaudit.modeling.transfer` dan `calibration_stats`:
- T1: dari PHQ-2 + demografi, prediksi skor item 3–9 ≥ 8.
- T2: dari item 1–8 + demografi, prediksi item 9 ≥ 1.

Bandingkan setiap arm dengan TRTR (sumber → evaluasi) dan dengan Mendeley v3/v4. Laporkan AUC (CI bootstrap), slope dan intercept kalibrasi.

**Transparansi KG** (khusus framing KG): untuk A7, simpan fakta yang diambil per item sehingga setiap jawaban bisa ditelusuri ke node dan edge sumbernya. Laporkan rata-rata jumlah fakta per item dan porsi per lapisan.

**Statistik:** CI bootstrap; selisih berpasangan antar-arm; koreksi Holm untuk H3–H6; variansi antar-replikasi dilaporkan; **rencana analisis di-commit setelah pilot** (tanpa registrasi OSF), termasuk aturan pemilihan α.

## 10. Protokol

- Kata-kata item PHQ-9 standar. Mode generasi: JSON, satu retry untuk output tidak valid, semua penolakan dicatat. Mode forced choice: token berikutnya dibatasi ke "0"–"3".
- **Pilot:** n = 100 persona NHANES, backbone 7–8B, semua arm. Tujuannya memperbaiki prompt dan parser, mengukur throughput, memilih α di validasi sumber, lalu membekukan protokol.
- **Penuh:** n = 1.000 per sel × 3 populasi, 3 replikasi untuk backbone utama.
- Rilis di Zenodo, dengan peringatan bahwa data sintetis bukan untuk penggunaan klinis.

## 11. Etika

Tidak ada subjek manusia baru (data publik dan dide-identifikasi). Tidak ada prompt jailbreak. Forced choice adalah prosedur standar untuk model open-weight dan dilaporkan transparan. Adapter LoRA dirilis dengan lisensi yang membatasi penggunaan klinis.

## 12. Linimasa (mulai 2026-12-12)

| Minggu | Kegiatan |
|---|---|
| 1 | Loader dan persona untuk Inggris, Lithuania, Brasil, Bangladesh (2), dan Kenya; cek lisensi Inggris; pilot diagnosis n = 100 untuk 7 sampel utama dan Kenya; metrik flattening (CDP); rencana analisis. |
| 2 | Run penuh: diagnosis (3 model × 7 sampel) dan perbaikan (sampel kecil × 7 sampel). Perkiraan 3–4 hari GPU. |
| 3–6 | Penulisan dan preprint. |

## 13. Risiko

| Risiko | Mitigasi |
|---|---|
| Bersinggungan dengan Sun 2026 atau MedKGEval | Kutip eksplisit. Fokus pada titik injeksi KG, kurva α, dan transfer. Unggah preprint. |
| B4 sendiri mengalahkan semua arm LLM | Tetap temuan penting: "pengetahuan terstruktur cukup; LLM tidak menambah nilai di populasi sumber". Uji transfer menentukan apakah LLM berguna di luar itu. |
| A7/A8 gagal di transfer | Laporkan sebagai batas pendekatan; diskusikan KG yang dibangun dari sampel kecil populasi target sebagai kerja lanjutan. |
| Constrained decoding mendistorsi distribusi | Laporkan `digit_mass`; bandingkan A4F dengan A4 (generasi bebas). |
| Kode LOINC item belum terverifikasi | Verifikasi ke LOINC sebelum rilis; sampai saat itu ditandai di KG dan tidak dipakai dalam prompt. |
| LoRA menghafal data sumber | Jarak ke tetangga terdekat; evaluasi hanya pada siklus dan negara yang tidak dilatih. |
| GPU laptop 24 GB, proses terputus | Generasi resumable; LoRA menyimpan adapter per epoch. |

## 14. Target jurnal

Hanya jurnal subscription/hybrid (lewat jalur non-OA) atau diamond OA:
- **Utama: *Behavior Research Methods*** (Springer). Responden simulasi adalah isu metode riset perilaku, dan templatenya `sn-jnl`, sama dengan naskah sekarang.
- **Alternatif:** *Journal of Affective Disorders* (Elsevier) atau *Social Psychiatry and Psychiatric Epidemiology* (Springer) untuk sudut kesehatan mental global; *Journal of Biomedical Informatics* bila bagian perbaikan ditonjolkan.
- **Diamond OA:** *Meta-Psychology* atau *DMLR*.
- Dihindari karena gold OA dengan APC: *npj Digital Medicine*, *JMIR Mental Health*.

## 15. Catatan implementasi (2026-12-11)

**Kode**
- `phqaudit/llm/`: `personas.py`, `prompts.py`, `parse.py`, `providers.py`, `samples.py`, `forced.py` (forced choice, `fuse` untuk A8, `context_fn` untuk A7).
- `phqaudit/kg/`: `build.py` (5 lapisan, ekspor JSON-LD/Turtle), `retrieve.py` (`context_for` untuk A3–A5, `sequential_facts` untuk A7, `kg_prior` untuk A8), `rag.py` (A2).
- `phqaudit/sequential.py`: tabel P(item j | jumlah sebelumnya) dengan pita jumlah 0, 1–2, 3–5, 6–9, 10+ dan n minimum 30 per sel (fallback ke pita terdekat). Dipakai bersama oleh A7, A8 dan B4.
- `phqaudit/baselines.py` (B0, B1, B2, B4) dan `phqaudit/distance.py`.
- Skrip: `06_build_kg.py`, `07_generate.py` (arm Ollama), `08_evaluate_synthetic.py`, `09_tstr.py`, `10_train_lora.py`, `11_generate_forced.py` (`--arms A1F A4F A7 A8 --alphas 0.25 0.5 0.75`; A6 dijalankan sendiri dengan `--adapter`).
- Test: 34 test di `tests/`, semuanya lulus, termasuk lapisan KG baru, ekspor Turtle dengan ID strata, tabel sekuensial, B4, dan fusi.

**Keputusan teknis**
- **Persona** diambil ulang dari baris demografi nyata populasi target (usia, jenis kelamin, tidur; tahun studi untuk Meksiko/Bangladesh). Jawaban item tidak pernah dipakai. Persona NHANES tidak disebut "mahasiswa".
- **A2**: teks DSM-5 berhak cipta, jadi korpusnya parafrase pengetahuan yang sama dengan A3 ditambah 4 paragraf pengecoh (`bge-m3`, top-4). A2 dan A3 hanya berbeda format.
- **A5**: identitas item dipermutasi dengan derangement tetap, dan urutan pita diacak.
- **KG baru tidak mengubah konteks A3–A5**: dicek untuk 100 persona pilot (identik), jadi hasil pilot A3–A5 tetap berlaku.
- **Penolakan**: Llama-3.1-8B menolak sebagian besar persona A1 tanpa konteks (pesan hotline). Request tidak valid diulang sekali dengan seed baru. Evaluasi melaporkan `invalid_first_attempt` dan `invalid_after_retry`.
- **A0**: batas token awal (200) memotong output batch sehingga 0 baris terbaca. `num_predict` sekarang 80 × baris + 200, dan parser menyelamatkan baris lengkap dari JSON terpotong. Pilot A0 perlu diulang.
- **LoRA**: Qwen2.5-7B-Instruct, NHANES 2005–2016 (n = 5.036, split 90/10), r = 16 di semua proyeksi, lr 2e-4, 2 epoch, bf16, loss hanya pada token jawaban. Adapter disimpan per epoch.
- **`calibration_stats`**: Newton diganti `brentq` berbatas; hasil identik bila Newton konvergen.
- **Belum dibangun**: CFA WLSMV, B3 (CTGAN), log fakta A7 per jawaban untuk metrik transparansi.

**Hasil pilot awal** (n = 100 NHANES, arm Ollama, sebelum A0 diulang):

| Sampel | C2ST | Catatan |
|---|---|---|
| NHANES sumber lawan evaluasi | 0,57 | Rujukan data nyata |
| B1 copula | 0,57 | rasio variasi 1,07 |
| Arm LLM A1–A5 | 0,74–1,00 | rasio variasi 1,3 sampai ∞ |

Arm KG statis (A3/A4) menaikkan rerata total ke 8–9 (nyata 4,7). Llama A4 punya similaritas korelasi residual terbaik di antara arm LLM (0,71). Beberapa sampel punya item konstan (q8 Qwen, q9 Llama A1). Ini mendukung H1 dan H3, dan menjadi motivasi A7/A8.

**Pilot forced choice (2026-12-12, Qwen2.5-7B, n = 100 NHANES):**

| Sampel | C2ST | Rerata total | Item 9 ≥ 1 |
|---|---|---|---|
| A6 LoRA | 0,52 | 3,4 | 2% |
| B1 copula / B4 | 0,57 / 0,59 | 3,1 / 3,0 | 3% / 1% |
| A8 α = 0,25 | 0,67 | 3,5 | 2% |
| A7b (tabel netral) | 0,88 | 6,4 | 25% |
| A1F | 0,91 | 5,7 | 1% |
| A4F, A7 | 0,98 | 8,5, 10,6 | 1%, 91% |

Data nyata: rerata total 4,7, item 9 ≥ 1 pada 9%.

- **A7 vs A7b**: menghapus kata gejala dan jawaban yang diulang menurunkan endorsement item 9 dari 91% ke 25%. Meski begitu, A7b tetap mengabaikan sebagian angka di konteks (tabel menyebut ~10%).
- **Pemilihan α** (siklus I, n = 200, KG dari D–H; diulang setelah bug persona validasi diperbaiki):

  | α | 0 (B4) | 0,05 | 0,1 | 0,25 | 0,5 | 0,75 | 1 (A1F) |
  |---|---|---|---|---|---|---|---|
  | C2ST | 0,57 | 0,52 | 0,60 | 0,71 | 0,81 | 0,89 | 0,92 |

  α terpilih tetap 0,05. Selisihnya dengan B4 berasal dari satu replikasi, jadi di populasi sumber LLM hampir tidak menambah nilai.

**Pilot transfer (2026-12-12, n = 100 per populasi, KG dan semua baseline dari NHANES):**

| Sampel | Meksiko C2ST | Bangladesh C2ST |
|---|---|---|
| B4 (KG tanpa LLM) | 0,84 | 0,94 |
| B1 copula | 0,77 | 0,93 |
| A6 LoRA | 0,78 | 0,93 |
| **A8 α = 0,05** | **0,68** | **0,91** |
| A8 α = 0,1 | 0,72 | 0,92 |
| A1F | 1,00 | 1,00 |
| A7b | 1,00 | 0,98 |
| NHANES nyata sebagai generator | 0,81 | 0,94 |

Data nyata: Meksiko rerata total 7,2, item 9 ≥ 1 pada 9%; Bangladesh 14,4 dan 62%.

- **Meksiko**: A8 paling baik di antara generator berbasis NHANES. Ini mungkin kebetulan: tingkat LLM hampir sama di semua populasi dan kebetulan dekat dengan Meksiko. Perlu diulang di sampel lain sebelum ditafsirkan.
- **Bangladesh**: semua generator gagal, karena pergeseran distribusinya terlalu besar untuk prior KG dari AS. Ini memotivasi eksperimen tambahan: lapisan populasi KG dibangun dari sampel kecil populasi target.
- **A7b** menghasilkan rerata ~14–16 di kedua negara. Kecocokannya dengan marginal Bangladesh adalah kebetulan, karena pola yang sama muncul di Meksiko (rerata nyata 7,2).

## 16. Daftar pustaka kerja

Yang ditandai "preprint" belum ditinjau sejawat. Venue, penulis dan angka perlu diverifikasi ke teks lengkap sebelum dikutip. MDKG (*Nature Communications*) tidak dikutip karena tidak bisa diverifikasi.

**LLM sebagai responden**
1. Argyle LP, et al. Out of one, many: Using language models to simulate human samples. *Political Analysis* 2023;31(3):337–351. arXiv 2209.06899
2. Bisbee J, et al. Synthetic replacements for human survey data? The perils of large language models. *Political Analysis* 2024;32:401–416. doi:10.1017/pan.2024.5
3. Dominguez-Olmedo R, Hardt M, Mendler-Dünner C. Questioning the survey responses of large language models. NeurIPS 2024. arXiv 2306.07951
4. Wang A, Morgenstern J, Dickerson JP. Large language models that replace human participants can harmfully misportray and flatten identity groups. arXiv 2402.01908 (cek venue)
5. Suh JJ, et al. Language model fine-tuning on scaled survey data for predicting distributions of public opinions. ACL 2025.
6. Lukauskas M, Šarkauskaitė V. Plausible but not valid: A psychometric audit of LLMs as synthetic survey respondents. arXiv 2608.14606 (preprint)
7. Milano N, Marocco D. Beyond persona prompting: Latent-conditioned language models as psychometrically valid synthetic respondents. arXiv 2611.35882 (preprint)

**LLM dan kesehatan mental**

8. Sun W, et al. The average patient: Do simulated psychiatric patients answer like real people? arXiv 2611.11679 (preprint)
9. Villarreal-Zegarra D, Bellido-Boza L. Generation of synthetic data in health surveys using large language models. medRxiv 2026 (preprint)
10. Jakobsen A, et al. Knowledge-guided retrieval-augmented generation for zero-shot psychiatric data. arXiv 2603.25186 (preprint)
11. GenPT: Beyond self-report for reliable LLM psychometrics via generative elicitation. arXiv 2606.00860 (preprint; cek penulis)
12. Risk and refusal: Mechanisms of LLM responses to suicidal ideation. arXiv 2610.22715 (preprint; cek penulis)

**KG dan LLM**

13. Pan S, Luo L, Wang Y, Chen C, Wang J, Wu X. Unifying large language models and knowledge graphs: A roadmap. *IEEE TKDE* 2024;36(7):3580–3599. arXiv 2306.08302
14. Sun J, et al. Think-on-Graph: Deep and responsible reasoning of large language model on knowledge graph. ICLR 2024. arXiv 2307.07697
15. Edge D, et al. From local to global: A graph RAG approach to query-focused summarization. arXiv 2404.16130
16. Li K, et al. Decoding on graphs: Faithful and sound reasoning on knowledge graphs through generation of well-formed chains. ACL 2025. (cek penulis)
17. Fan C, et al. On giant's shoulders: Effortless weak to strong by dynamic logits fusion. NeurIPS 2024. arXiv 2406.15480
18. Hinton GE. Training products of experts by minimizing contrastive divergence. *Neural Computation* 2002;14(8):1771–1800.
19. Geng S, Josifoski M, Peyrard M, West R. Grammar-constrained decoding for structured NLP tasks without finetuning. EMNLP 2023. arXiv 2305.13971
20. Park K, Wang J, Berg-Kirkpatrick T, Polikarpova N, D'Antoni L. Grammar-aligned decoding. NeurIPS 2024. arXiv 2405.21047
21. Capstick A, Krishnan RG, Barnaghi P. AutoElicit: Using large language models for expert prior elicitation in predictive modelling. ICML 2025. arXiv 2411.17284
22. MedKGEval. arXiv 2510.12224 (preprint; cek penulis dan judul lengkap)
23. Clinical knowledge graph construction with multiple LLMs. arXiv 2601.01844 (preprint; cek penulis dan judul lengkap)

**Pengetahuan dan data sintetis**

24. Karpatne A, et al. Theory-guided data science: A new paradigm for scientific discovery from data. *IEEE TKDE* 2017;29(10):2318–2331. arXiv 1612.08544
25. Karpatne A, Jia X, Kumar V. Knowledge-guided machine learning: Current trends and future prospects. arXiv 2403.15989 (2024)
26. Borisov V, Seßler K, Leemann T, Pawelczyk M, Kasneci G. Language models are realistic tabular data generators. ICLR 2023. arXiv 2210.06280
27. Zhang J, Cormode G, Procopiuc CM, Srivastava D, Xiao X. PrivBayes: Private data release via Bayesian networks. *ACM TODS* 2017.
28. Ping H, Stoyanovich J, Howe B. DataSynthesizer: Privacy-preserving synthetic datasets. SSDBM 2017.

**PHQ-9, jaringan gejala, ontologi**

29. Kroenke K, Spitzer RL, Williams JBW. The PHQ-9. *J Gen Intern Med* 2001. (sudah di references.bib)
30. Samejima F. Estimation of latent ability using a response pattern of graded scores. *Psychometrika Monograph* 1969;17.
31. Park SC, et al. 2022. Network analysis of PHQ-9 items, sampel Korea n = 8.741. (cek judul dan jurnal)
32. Núñez D, et al. 2024. Jaringan gejala PHQ-9. *European Psychiatry*. (cek judul lengkap)
33. Schriml LM, et al. The Human Disease Ontology 2022 update. *Nucleic Acids Research* 2022;50(D1):D1255–D1261.
34. LOINC: Patient Health Questionnaire 9 item (PHQ-9) panel, 44249-1. Regenstrief Institute.

**Evaluasi dan leakage**

35. Esteban C, Hyland SL, Rätsch G. Real-valued (medical) time series generation with recurrent conditional GANs. arXiv 1706.02633 (TSTR)
36. Lopez-Paz D, Oquab M. Revisiting classifier two-sample tests. ICLR 2017.
37. Critical challenges and guidelines in evaluating synthetic tabular data: A systematic review. arXiv 2504.18544
38. Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 2023. (sudah di references.bib)

**Kesesuaian budaya, flattening, dan data sedikit** (ditambahkan di draf 4)

39. Cultural divergence preservation: Diagnosing flattening and caricature in LLM-simulated survey populations. arXiv 2609.29928 (preprint; cek penulis)
40. Simulated responses from large language models are weak proxies for human economic preferences across 74 countries. *Nature Human Behaviour* 2026. https://www.nature.com/articles/s41562-026-02611-4 (cek penulis)
41. AlKhamissi B, et al. Investigating cultural alignment of large language models. ACL 2024. arXiv 2402.13231
42. Matching-LLM: Historically anchored synthetic prediction of public opinion and elections. arXiv 2411.01582 (cek penulis)
43. Meister N, Guestrin C, Hashimoto T. Benchmarking distributional alignment of large language models. NAACL 2025. arXiv 2411.05403
44. Instruction-tuned language models cannot sample from distributions they can describe. arXiv 2607.25292 (preprint; cek penulis)
45. Seedat N, Huynh N, van Breugel B, van der Schaar M. Curated LLM: Synergy of LLMs and data curation for tabular augmentation in low-data regimes. ICML 2024 (PMLR 235:44060–44092).
46. Studi simulasi copula, synthpop, CTGAN, TVAE, dan tabula. *JMIR AI* 2025;e65729. (cek judul dan penulis)
47. Studi komparatif generator data sintetis pada dataset kesehatan kecil. *JMIR* 2026;e88678. (cek judul dan penulis)
48. Valid survey simulations with limited human data. arXiv 2510.11408; ACL 2026. (cek penulis)
49. Ludwig J, et al. Panduan metode LLM untuk ilmu sosial. NBER Summer Institute 2026. (cek judul)
50. Measurement invariance of the PHQ-9 and GAD-7 across four European countries during the COVID-19 pandemic. PMC8886334. (cek penulis)
51. Depressive symptoms among medical students: comparing three measures in nine countries. PubMed 42863429. (cek penulis)

**Pesaing terdekat** (ditambahkan di draf 5)

59. Keough P. Plausible patients, impossible populations: Auditing epidemiological fidelity in large language model mental health simulations. arXiv 2604.17359 (preprint)
60. Shen Q, Han Y. The reliability illusion in synthetic patients: Psychometric misalignment of open-weight LLMs on PHQ-9 and GAD-7. CLPsych 2026:88–99.
61. Wang C. Silicon sampling answers with country-level assumptions, not individual attitudes: Cross-national evidence from the European Social Survey. arXiv 2609.16395 (preprint)
62. Pataranutaporn P, Powdthavee N, Archiwaranguprok C, Maes P. Simulating human well-being with large language models: Systematic validation and misestimation across 64,000 individuals from 64 countries. *PNAS* 2025;122(48):e2519394122.
63. Huang C, Wu Y, Wang K. How many human survey respondents is a large language model worth? An uncertainty quantification perspective. arXiv 2502.17773
64. Bang G, Kim D, Seo J, Min M. What is a simulated respondent worth? Stretching survey budgets with language models. arXiv 2611.38214 (preprint)
65. Kim H. Partial pooling beats synthetic respondents as estimators, not as covariates: A preregistered small-sample tournament. arXiv 2611.14526 (preprint)
66. Choi EC, et al. Beyond the mean: Three-axis fidelity for aligning LLM-based survey simulators from small pilot data. arXiv 2606.28963 (preprint)
67. Kumagae Y, Kaneko M. Silicon samples match the answers but not the respondents. arXiv 2610.30900 (preprint)
68. Ivetta G, Moradbakhti L, Calvo RA. Synthetic social data: Trials and tribulations. arXiv 2510.19952 (preprint)
69. Huang J, Li M, Shao S. Simulating respondents, not single questions: Coherent survey generation with large language models. arXiv 2609.34828 (preprint)
70. Jutras-Dubé P, et al. Copula-based transferable models for synthetic population generation. arXiv 2302.09193 (cek versi terbit)
71. Chapala S, Mironov M, Deng S. Mitigating social desirability bias in random silicon sampling. *TMLR* 09/2026. arXiv 2512.22725
72. Marciaga L, et al. Generating public health responses using survey-augmented large language models. arXiv 2606.21820 (preprint)
73. König C, et al. The benefits of fixed item parameter calibration for parameter accuracy in small sample situations in large-scale assessments. *Educational Measurement: Issues and Practice* 2021. doi:10.1111/emip.12381 (cek penulis)
74. Migrating from a legacy fixed-format measure to CAT administration: Calibrating the PHQ-9 to the PROMIS depression measures. PMC3175024. (cek penulis)
75. Rethinking psychometrics through LLMs: How item semantics shape measurement and prediction in psychological questionnaires. *Scientific Reports* 2025. doi:10.1038/s41598-025-21289-8 (cek penulis)
76. Han S, et al. A generation-calibration-verification framework for synthetic-persona LLM survey responses: Conditional use with small calibration samples. IEIE 2026. doi:10.5573/ieie.2026.63.11.199 (cek penulis dan nama jurnal)
77. Panda S. Out of one, many? A logistic regression passes the same test. arXiv 2612.12946 (preprint)
78. O'Malley A. Social desirability bias in health screening questionnaire responses generated by OpenAI models: Quantitative experimental study. *JMIR Formative Research* 2026;10:e92057. doi:10.2196/92057
79. Hanson RW, Moore TM, Teed AR. Large language models for depression assessment: Simulating patients and clinicians in MADRS administration. PsyArXiv 2026. doi:10.31234/osf.io/7h6ud_v1 (preprint)
80. Cipriani E, Okopnyi P, Menicucci D. Testing the in silico development of psychometric scales: Feasibility of representative population data simulation with LLMs. 2026. doi:10.1016/j.chbr.2026.101481
81. Lee G, Wang Y. Can open-weight large language models (LLMs) simulate human survey populations? A cross-instrument calibration study. arXiv 2609.32638 (preprint)
82. Chae D, Lee J, Lee EH. Internal structure of the Patient Health Questionnaire-9: A systematic review and meta-analysis. 2024. doi:10.1016/j.anr.2024.12.005
83. Murray, et al. Measuring antenatal depressive symptoms across the world: A validation and cross-country invariance analysis of the PHQ-9. 2022. doi:10.1037/pas0001154 (cek judul lengkap)

**Dataset**

52. Akram U, et al. Prevalence of anxiety, depression, mania, insomnia, stress, suicidal ideation, psychotic experiences, & loneliness in UK university students. *Scientific Data* 2023. doi:10.1038/s41597-023-02520-5. Data: figshare 24052236.
53. Validity and reliability of the Patient Health Questionnaire scale (PHQ-9) among university students of Bangladesh. *PLOS ONE* 2022. doi:10.1371/journal.pone.0269634 (cek penulis)
54. Validation of the patient health questionnaire-9 and the generalized anxiety disorder-7 in Lithuanian student sample. *PLOS ONE* 2022. doi:10.1371/journal.pone.0263027 (cek penulis)
55. Instituto Brasileiro de Geografia e Estatística (IBGE). Pesquisa Nacional de Saúde 2019, microdados (versi 2022-05-25).
56. Dataset studi PrEP pada perempuan muda di Kenya barat. Dryad. doi:10.5061/dryad.6q573n6b9 (cek judul dan penulis)
57. López Tavera L, García A. PHQ-9, GAD-7 and Epworth Sleepiness Scale scores of Mexican medical students. figshare. doi:10.6084/m9.figshare.1305817
58. Syeed et al. Dataset kesehatan mental mahasiswa Bangladesh. figshare. doi:10.6084/m9.figshare.25771164
