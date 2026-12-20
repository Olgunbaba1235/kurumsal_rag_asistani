"""İzmir sentetik sanayi şirketi (Ege Hassas Makine ve Otomasyon A.Ş.) demo belge üreteci.

6 departman / konu için gerçek .docx, .xlsx, .txt ve .md dosyalarını data/izmir_demo_docs/
altında deterministik olarak oluşturur. Tüm şirket, ürün, fiyat ve kurallar açıkça sentetiktir.
"""

from __future__ import annotations

from pathlib import Path

from docx import Document as DocxDocument
from openpyxl import Workbook

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "izmir_demo_docs"

# Departman eşlemesi (seed ve eval için ortak)
IZMIR_DOC_SPECS: list[tuple[str, str]] = [
    ("IK_Yonetmeligi_2026.docx", "İnsan Kaynakları"),
    ("Satin_Alma_Proseduru_2026.md", "Satın Alma"),
    ("Urun_Katalogu_CNC_Otomasyon_2026.xlsx", "Ürün Kataloğu"),
    ("Teknik_Sartname_IP65_Rulman_ve_Pano.txt", "Teknik Şartname"),
    ("Finans_ve_Harcama_Kurallari_2026.md", "Finans"),
    ("Satis_ve_Iskonto_Proseduru_2026.md", "Satış"),
]


def _write_ik_docx(path: Path) -> None:
    doc = DocxDocument()
    doc.add_heading("Ege Hassas Makine ve Otomasyon A.Ş. — İnsan Kaynakları Yönetmeliği (2026 · Sentetik)", level=1)
    doc.add_paragraph(
        "Belge Kodu: EHM-IK-2026-V2 | Yürürlük: 01.01.2026 | Konum: Çiğli Atatürk Organize Sanayi Bölgesi (AOSB), İzmir."
    )

    doc.add_heading("1. Yıllık Ücretli İzin Süreleri", level=2)
    doc.add_paragraph(
        "Ege Hassas Makine çalışanları, deneme süresi dahil en az 1 yıl kıdemi doldurduktan sonra "
        "aşağıdaki tabloda yer alan yıllık ücretli izin haklarını kazanır. Yıllık izin talepleri "
        "en az 10 iş günü önceden İK sisteminden onaya sunulmalıdır."
    )
    t1 = doc.add_table(rows=4, cols=3)
    headers1 = ["Kıdem Süresi", "Yıllık İzin Hakkı", "Açıklama"]
    rows1 = [
        ["1 yıldan 5 yıla kadar (5 yıl dahil)", "14 iş günü", "50 yaş üzeri çalışanlar en az 20 iş günü"],
        ["5 yıldan fazla 15 yıldan az", "20 iş günü", "Tek seferde en az 10 gün bölünmeden kullanılır"],
        ["15 yıl ve üzeri", "26 iş günü", "Üst yönetim ek 2 gün kıdem izni verebilir"],
    ]
    for c, h in enumerate(headers1):
        t1.rows[0].cells[c].text = h
    for r, row in enumerate(rows1, start=1):
        for c, val in enumerate(row):
            t1.rows[r].cells[c].text = val

    doc.add_heading("2. Mazeret, Doğum ve Süt İzinleri", level=2)
    doc.add_paragraph(
        "Çalışanlara aşağıdaki ücretli mazeret izinleri tanınır: Evlilik izni 3 gün, "
        "babalık (eşin doğum yapması) izni 5 gün, birinci derece yakın vefatı (ölüm) izni 3 gün, "
        "evlat edinme izni 3 gün. Kadın çalışanlara 1 yaşından küçük çocuklarını emzirmeleri için "
        "günde toplam 1,5 saat süt izni verilir."
    )

    doc.add_heading("3. Vardiya Saatleri, Fazla Mesai ve Yan Haklar", level=2)
    doc.add_paragraph(
        "Üretim tesisinde iki ana vardiya uygulanır: 1. Vardiya (Gündüz) 07:30 – 16:00, "
        "2. Vardiya (Akşam) 16:00 – 00:30. Haftalık yasal çalışma süresi 45 saattir. "
        "45 saati aşan çalışmalar fazla mesai sayılır ve saatlik normal ücretin %50 zamlı tutarıyla ödenir. "
        "Bir çalışanın yıllık toplam fazla mesai süresi 270 saati geçemez. "
        "Resmî tatil ve bayram çalışmalarında %100 zamlı ek ödeme uygulanır."
    )
    doc.add_paragraph(
        "Yan haklar kapsamında tüm çalışanlara günlük 380 TL yemek kartı yüklenir. "
        "İzmir içi personel servis güzergâhları Karşıyaka, Bornova, Buca, Çiğli ve Menemen hatlarını kapsar. "
        "Özel tamamlayıcı sağlık sigortası 6 aylık kıdemi dolduran tüm personele sağlanır."
    )

    doc.add_heading("4. Disiplin Süreci ve İş Sağlığı Güvenliği (İSG)", level=2)
    doc.add_paragraph(
        "Disiplin kuruluna sevk edilen çalışandan yazılı savunma için en az 5 iş günü süre tanınır. "
        "CNC atölyesinde çelik burunlu iş ayakkabısı, koruyucu gözlük ve kulak tıkacı kullanımı zorunludur. "
        "Kişisel koruyucu donanım (KKD) yılda iki kez ücretsiz yenilenir."
    )
    doc.save(path)


def _write_procurement_md(path: Path) -> None:
    content = """# Ege Hassas Makine ve Otomasyon A.Ş. — Satın Alma Prosedürü (2026 · Sentetik)

Belge Kodu: EHM-SA-2026-V2 | Yürürlük: 01.02.2026 | Departman: Satın Alma

## 1. Teklif Toplama Eşikleri
Satın alma taleplerinde tutara göre aşağıdaki asgari yazılı teklif sayıları zorunludur:

| Tutar Aralığı (KDV Hariç) | Asgari Yazılı Teklif | Zorunlu Değerlendirme |
| --- | --- | --- |
| 0 – 25.000 TL | En az 1 teklif | Satın Alma Uzmanı fiyat doğrulaması |
| 25.001 – 150.000 TL | En az 2 teklif | Karşılaştırma tablosu ve teslimat analizi |
| 150.001 TL ve üzeri | En az 3 teklif | Satın Alma Komisyonu + Teknik Uygunluk Raporu |

## 2. Satın Alma Onay Matrisi
Her satın alma siparişi (PO) aşağıdaki onay limitlerine göre yetkilendirilir; talebi açan kişi kendi siparişini onaylayamaz (görev ayrılığı zorunludur):

- **0 – 50.000 TL:** Satın Alma Müdürü (tek onay).
- **50.001 – 250.000 TL:** Satın Alma Müdürü + Genel Müdür Yardımcısı (çift onay).
- **250.001 TL ve üzeri:** Genel Müdür + Finans Direktörü (çift üst düzey onay).

## 3. Acil Üretim Duruşu Alımları
Kritik CNC tezgâhlarının durması halinde acil yedek parça alımı için 75.000 TL üst sınırıyla tek teklifle sipariş geçilebilir. Ancak alımı takip eden 24 saat içinde bakım tutanağı eklenerek Genel Müdür Yardımcısı sonradan onayı alınmalıdır.

## 4. Tedarikçi Değerlendirme ve Banka (IBAN) Doğrulama Kuralı
- Onaylı tedarikçi listesine girmek için yıllık performans puanı en az 75/100 olmalıdır.
- Zamanında teslimat oranı %85'in altına düşen tedarikçiler uyarı listesine alınır ve yeni tekliflerde risk primi uygulanır.
- Yeni bir tedarikçi IBAN kaydı veya banka hesabı değişikliği, Satın Alma talebinden sonra Finans departmanından bağımsız ikinci bir yetkili tarafından doğrulanmadan ödemeye açılamaz.
- Teknik şartnameye (ör. IP65 veya ISO 9001) uymayan hiçbir teklif, fiyatı en düşük olsa dahi otomatik olarak onaylanamaz.
"""
    path.write_text(content, encoding="utf-8")


def _write_catalog_xlsx(path: Path) -> None:
    wb = Workbook()

    ws1 = wb.active
    assert ws1 is not None
    ws1.title = "CNC_Rulmanlar"
    ws1.append(["Ürün Kodu", "Ürün Adı", "Koruma Sınıfı", "Maksimum Devir (RPM)", "Birim Fiyat (TRY)", "Garanti (Ay)", "Teslim Süresi (Gün)"])
    ws1.append(["RLM-6205-2RS", "CNC Mil Rulmanı 6205-2RS", "IP65", 18000, 428, 24, 6])
    ws1.append(["RLM-6308-ZZ", "Ağır Yük Rulman 6308-ZZ", "IP54", 12000, 890, 18, 5])
    ws1.append(["RLM-7206-B", "Eğik Bilyalı Hassas Rulman 7206-B-TVP", "IP65", 22000, 1450, 24, 10])
    ws1.append(["RLM-NU207", "Silindirik Makaralı Rulman NU-207-ECP", "IP65", 11000, 1920, 24, 12])

    ws2 = wb.create_sheet("Servo_Suruculer")
    ws2.append(["Ürün Kodu", "Model", "Güç (kW)", "Besleme Voltajı", "Birim Fiyat (TRY)", "Garanti (Ay)", "Teslim Süresi (Gün)"])
    ws2.append(["EHM-SV400", "Kompakt Servo Sürücü 0.4 kW", "0.4 kW", "220V Mono", 9800, 24, 7])
    ws2.append(["EHM-SV750", "Endüstriyel Servo Sürücü 0.75 kW", "0.75 kW", "220V Mono", 13400, 24, 7])
    ws2.append(["EHM-SV1500", "Yüksek Tork Servo Sürücü 1.5 kW", "1.5 kW", "380V Trifaze", 21500, 36, 10])
    ws2.append(["EHM-SV3000", "Ağır Hizmet Servo Sürücü 3.0 kW", "3.0 kW", "380V Trifaze", 34900, 36, 14])

    ws3 = wb.create_sheet("Pnomatik_Valfler")
    ws3.append(["Ürün Kodu", "Açıklama", "Bobin Voltajı", "Koruma Sınıfı", "Birim Fiyat (TRY)", "Garanti (Ay)", "Basınç (Bar)"])
    ws3.append(["VLF-52-G14", "5/2 Yön Kontrol Valfi G1/4", "24V DC", "IP65", 1150, 12, "2-10 bar"])
    ws3.append(["VLF-53-G14", "5/3 Orta Kapalı Yön Valfi G1/4", "24V DC", "IP65", 1620, 12, "2-10 bar"])
    ws3.append(["REG-FR-G12", "Filtre Regülatör Şartlandırıcı G1/2", "Mekanik", "IP65", 2340, 18, "0.5-10 bar"])

    wb.save(path)


def _write_tech_spec_txt(path: Path) -> None:
    content = """EGE HASSAS MAKİNE VE OTOMASYON A.Ş. — TEKNİK ŞARTNAME (EHM-TS-2026-01 · SENTETİK)

BÖLÜM 1: CNC İŞ MİLİ RULMANLARI TEKNİK GEREKSİNİMLERİ
1.1 Sızdırmazlık Sınıfı: Tüm CNC iş mili rulmanları en az IP65 toz ve sıvı sızdırmazlık standardına sahip olmalıdır. IP54 veya açık tip rulmanlar soğutma sıvısı teması nedeniyle kabul edilmez.
1.2 Çalışma Sıcaklığı: Sürekli çalışma sıcaklık aralığı -20°C ile +120°C arasında olmalıdır.
1.3 Radyal Boşluk ve Hassasiyet: ISO P4 hassasiyet sınıfı ve C3 radyal boşluk toleransı zorunludur.
1.4 Gürültü Sınırı: Nominal devirde maksimum akustik gürültü seviyesi 58 dB değerini aşmamalıdır.
1.5 Sertifikasyon: Her parti sevkiyatla birlikte ISO 9001:2015 kalite belgesi, CE uygunluk beyanı ve üretici malzeme test sertifikası (EN 10204 3.1) teslim edilmelidir.

BÖLÜM 2: OTOMASYON PANO VE ELEKTRİK KABİNİ ŞARTNAMESİ
2.1 Gövde Sac Kalınlığı: Otomasyon panoları en az 2,0 mm kalınlığında DKP sacdan imal edilmelidir.
2.2 Boya ve Kaplama: İç ve dış yüzeyler RAL 7035 renginde elektrostatik toz boya (min 70 mikron) ile kaplanmalıdır.
2.3 Pano Koruma ve Soğutma: Pano koruma sınıfı IP65 olmalı, iç ortam sıcaklığı 40°C üzerine çıktığında devreye giren termostatlı fan filtresi bulunmalıdır.
2.4 Topraklama: Pano kapısı ve montaj plakası en az 6 mm² sarı-yeşil bakır kablo ile ana topraklama barasına bağlanmalıdır.

BÖLÜM 3: GİRİŞ KALİTE KONTROL VE KABUL TESTLERİ
3.1 Numune Kontrolü: Kritik rulmanlarda %100 boyutsal ve görsel kontrol, standart bağlantı elemanlarında AQL 1.0 örnekleme planı uygulanır.
3.2 Ret ve İade Süresi: Teknik şartnameye uymayan veya sertifikasız gelen partiler giriş kalite kontrol tarafından reddedilir ve tedarikçi 48 saat içinde ürünleri Çiğli AOSB deposundan kendi nakliyesiyle geri almak zorundadır.
"""
    path.write_text(content, encoding="utf-8")


def _write_finance_md(path: Path) -> None:
    content = """# Ege Hassas Makine ve Otomasyon A.Ş. — Finans ve Harcama Kuralları (2026 · Sentetik)

Belge Kodu: EHM-FN-2026-V2 | Yürürlük: 01.01.2026 | Departman: Finans

## 1. Tedarikçi Fatura Ödeme Takvimi ve Vadeler
- Tedarikçi fatura ödemeleri her ayın **10'u ve 25'i** tarihlerinde toplu banka transferiyle gerçekleştirilir.
- Standart ticari ödeme vadesi fatura tarihinden itibaren **45 gündür**.
- Fatura tarihinden itibaren 15 gün içinde ödeme talep eden tedarikçilerden en az **%2,5 erken ödeme iskontosu** alınır.
- Üçlü eşleştirme (3-way match: Sipariş + İrsaliye + Fatura) tamamlanmamış faturalar ödeme listesine alınmaz.

## 2. Seyahat Harcırahı ve Konaklama Tavanları
- **Yurt içi günlük yemek/harcırah limiti:** 1.450 TL/gün.
- **Yurt içi konaklama tavanı:** 4.200 TL/gece (İstanbul ve Ankara için %20 artışla 5.040 TL/gece).
- **Yurt dışı (Avrupa) günlük harcırah:** 95 EUR/gün (konaklama hariç).
- Uçak biletleri ekonomi sınıfında alınır; 6 saatten uzun kıtalararası uçuşlarda Genel Müdür onayıyla esnek ekonomi tercih edilebilir.

## 3. İş Avansı, Masraf Kapatma ve Kurumsal Kart Limitleri
- Personel iş avansı üst sınırı **15.000 TL** olup seyahat veya görevin bitiminden itibaren **7 iş günü** içinde fatura/fişlerle kapatılmalıdır.
- Fişi veya e-faturası ibraz edilmeyen harcamalar ödenmez; özellikle 50.000 TL üzerindeki tek seferlik giderlerde sözleşme eki de zorunludur.
- Kurumsal kredi kartı aylık harcama limitleri: Departman Müdürleri **40.000 TL**, Direktörler **120.000 TL**.
"""
    path.write_text(content, encoding="utf-8")


def _write_sales_md(path: Path) -> None:
    content = """# Ege Hassas Makine ve Otomasyon A.Ş. — Satış ve İskonto Prosedürü (2026 · Sentetik)

Belge Kodu: EHM-ST-2026-V2 | Yürürlük: 01.01.2026 | Departman: Satış

## 1. Teklif Geçerlilik ve İskonto Yetki Matrisi
- Tüm B2B fiyat tekliflerinin standart geçerlilik süresi düzenleme tarihinden itibaren **15 takvim günüdür**.
- Dövizli (EUR/USD) tekliflerde fatura tarihindeki TCMB Döviz Satış Kuru esas alınır.

| İskonto Oranı | Onay Yetkilisi |
| --- | --- |
| %0 – %5,0 | Satış Temsilcisi |
| %5,1 – %12,0 | Satış Müdürü |
| %12,1 – %20,0 | Genel Müdür |
| %20,1 ve üzeri | Yönetim Kurulu Onayı |

## 2. Ödeme Koşulları ve Teslimat
- 250.000 TL ve üzeri yeni müşteri siparişlerinde **%30 peşinat**, kalan **%70 sevkiyat öncesi** tahsil edilir veya en fazla **60 gün vadeli kesin banka teminat mektubu** kabul edilir.
- Standart teslimat şekli Çiğli AOSB fabrika teslimi (**EXW İzmir**) şeklindedir.
- 100.000 TL ve üzeri siparişlerde Ege Bölgesi (İzmir, Manisa, Aydın, Denizli) içine ücretsiz nakliye sağlanır.

## 3. İade ve Garanti Prosedürü
- Standart stok ürünlerinde kullanılmamış ve orijinal ambalajlı olmak şartıyla teslimattan itibaren **14 gün** içinde iade kabul edilir.
- Müşteriye özel ölçü veya yazılımla üretilen **özel imalat ürünlerde iade kabul edilmez**.
- Garanti süresi içinde üretim kaynaklı arızalı olduğu teknik servisçe onaylanan ürünler **5 iş günü** içinde birebir yenisiyle değiştirilir.
"""
    path.write_text(content, encoding="utf-8")


def generate_all() -> list[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "IK_Yonetmeligi_2026.docx": _write_ik_docx,
        "Satin_Alma_Proseduru_2026.md": _write_procurement_md,
        "Urun_Katalogu_CNC_Otomasyon_2026.xlsx": _write_catalog_xlsx,
        "Teknik_Sartname_IP65_Rulman_ve_Pano.txt": _write_tech_spec_txt,
        "Finans_ve_Harcama_Kurallari_2026.md": _write_finance_md,
        "Satis_ve_Iskonto_Proseduru_2026.md": _write_sales_md,
    }
    paths: list[Path] = []
    for name, fn in builders.items():
        p = OUT_DIR / name
        fn(p)
        paths.append(p)
    return paths


if __name__ == "__main__":
    created = generate_all()
    print(f"Generated {len(created)} synthetic Izmir industrial documents in {OUT_DIR}:")
    for p in created:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")
