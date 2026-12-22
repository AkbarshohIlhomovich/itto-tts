# itto-tts

[English](README.md) | **O'zbekcha**

O'zbekcha matnni ovozga aylantirish, oddiy protsessorda: ovoz uzunligidan taxminan 10 barobar tez, birinchi tovush ~50 ms da,
~215 MB xotira. Videokarta ham, bulut ham kerak emas.

> itto-tts - Telegram'dagi shaxsiy yordamchi **ITTO**ning ovozi. Uning jufti
> [itto-stt](https://github.com/AkbarshohIlhomovich/itto-stt) nutqni matnga o'giradi.

```bash
itto-tts "Assalomu alaykum! Uchrashuv soat 14:30 da boshlanadi." -o salom.wav
```

**Nima bizniki, nima bizniki emas.** Model va ovozlar - [Gapi](https://gapi.uz) jamoasining
[Gapiring Edge v2](https://huggingface.co/islomov/gapi-uz-gapiring-v2) modeli, u
[Kyutai Pocket TTS](https://huggingface.co/kyutai/pocket-tts) asosida qilingan. Biz shu model uchun yangi dvigatel yozdik:
ONNX Runtime o'rniga AVX2 buyruqlari bilan ishlaydigan ~900 qator C kodi va kichik Python paketi.

Eshitib ko'ring: [salomlashuv, ayol](samples/salom-f1.mp3) · [raqamlar, erkak](samples/raqamlar-m1.mp3) · [hikoya, erkak](samples/hikoya-m1.mp3)

## Tezlik

Intel Broadwell serverining 4 ta virtual yadrosi (AVX2 bor, AVX-512 yo'q), server o'sha paytda boshqa ishlar bilan ham band
edi (o'rtacha yuklama 5-7). 5 martadan o'rtachasi (mediana), `f1` ovozi, model oldindan xotirada.

| Matn | Ovoz | itto-tts, 4 oqim | `gapiring` 0.2.1, 2 oqim (standart sozlama) |
|---|---|---|---|
| qisqa | 3.4 s | **0.41 s**, birinchi tovush 39 ms | 1.01 s, birinchi tovush 56 ms |
| raqamli | 7.8 s | **0.89 s**, birinchi tovush 74 ms | 2.65 s, birinchi tovush 119 ms |
| uzun | 11.8 s | **1.15 s**, birinchi tovush 50 ms | 3.59 s, birinchi tovush 77 ms |
| eng ko'p xotira | | **214 MB** | 306 MB |

Bu serverda asl paket 4 oqimda 2 oqimdagidan sekinroq ishladi, shuning uchun uning yaxshiroq natijasi olingan. itto-tts uzun
matnni 2 oqimda 1.23 s da, 1 oqimda 2.14 s da tayyorladi. O'zingizda o'lchash: `python scripts/bench.py --compare`.

Ovoz o'sha-o'sha: og'irliklarning int8 qiymatlari o'zgarmagan. Nutqni tanish dasturi bilan tekshirganda 40 ta yozuvdan 31 tasi
xatosiz o'qildi, asl paketda 30 tasi; xatolarning ko'pi - dastur sonlarni so'z emas, raqam bilan yozgani.

Tezlik qayerdan:

- hisob-kitob shu modelning o'lchamlariga moslab yozilgan, og'irliklar o'qilish tartibida joylashtirilgan;
- ovoz yasovchi qism alohida oqimda, til modeli bilan bir vaqtda ishlaydi;
- uzun matnning gaplari birgalikda, bitta to'plam qilib yasaladi;
- har bir ovozning holati bir marta, ishga tushganda hisoblanadi.

## O'rnatish

Kerak bo'ladi: Linux, AVX2, FMA va F16C bor x86-64 protsessor (Intel 2013, AMD 2015 yildan), Python 3.10+ va C kompilyatori.

```bash
git clone https://github.com/AkbarshohIlhomovich/itto-tts
cd itto-tts
./scripts/build.sh              # gcc yoki clang; ular bo'lmasa: pip install ziglang, keyin qayta ishga tushiring
pip install -e ".[ffmpeg]"      # .mp3/.ogg uchun; tizimda ffmpeg bo'lsa, [ffmpeg] shart emas
```

Birinchi marta ishga tushganda model Hugging Face'dan yuklanadi (~113 MB) va `~/.cache/itto-tts` ga qayta joylanadi. Keyin
internet kerak emas. Boshqa papka: `ITTO_TTS_MODEL=/yo'l/model`.

## Buyruq qatori

```bash
itto-tts "Rahmat, salomat bo'ling." -o rahmat.ogg --voice m1            # erkak ovozi
itto-tts -f hikoya.txt -o hikoya.mp3 --role narrator --manner tale      # fayldan, ertak ohangida
itto-tts "Salom!" -o - | aplay -f S16_LE -r 24000                       # yasalishi bilan eshitish
itto-tts --normalize "Narxi 1 250 000 so'm"                             # Narxi bir million ikki yuz ellik ming so'm.
```

Ovozlar: `f1` (ayol), `m1` (erkak). `--pace slow|fast` - sur'at, `--seed N` - o'sha matnning boshqacha o'qilishi,
`-v` - sarflangan vaqt.

| `--role` | Kim | `--manner` |
|---|---|---|
| `assistant`, `assistant_formal` | yordamchi | `neutral` `warm` `cheerful` `empathetic` `calm` `dictation` `soothing` `serious` |
| `operator` | operator | `neutral` `warm` `cheerful` `empathetic` `calm` `dictation` `persuasive` `brisk` `serious` |
| `narrator` | hikoyachi | `book` `article` `news` `tale` |
| `emotional` | hissiyotli suhbatdosh | `angry` `upset` `irritated` `worried` `tired` `sceptical` `confused` `hurried` `joking` `grateful` `curious` `friendly` `calm` `elderly` |

## Python'dan

```python
from itto_tts import TTS, to_int16

tts = TTS()                                             # ~1 s; bitta obyektni saqlab, qayta ishlating
tts.save("salom.wav", "Assalomu alaykum!", voice="f1", manner="warm")

ovoz = tts.speak("Bugun havo ochiq.", voice="m1")       # float32, 24 kHz, mono

for bolak in tts.stream("Eshitaman, bemalol gapiring."):  # avval 80 ms, keyin 240 ms gacha bo'laklar
    ijro(to_int16(bolak).tobytes())
```

Fayl uchun `speak` tezroq, jonli suhbat (masalan, qo'ng'iroq) uchun `stream`. Bitta obyektni bir nechta oqimdan ishlatsa
bo'ladi. Son, sana, vaqt, pul va o'lchov birliklari so'z bilan o'qiladi.

Cheklovlar: faqat x86-64 Linux (ARM va Windows yo'q), ikkita ovoz, faqat Edge v2 modeli.

## Sinovlar

```bash
pip install -e ".[test]"
pytest
```

## Litsenziya

Kod: MIT ([LICENSE](LICENSE)). Model, ovozlar va `samples/` dagi yozuvlar:
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ularni yoki ular bilan yasalgan ovozni tarqatsangiz, shu yozuvni qo'shing:

> Gapiring by Gapi (https://gapi.uz), an adaptation of Kyutai Pocket TTS (https://huggingface.co/kyutai/pocket-tts), CC BY 4.0

Model fayllaridagi o'zgarish: AVX2 uchun bitta faylga qayta joylangan (int8 qiymatlar o'zgarmagan, matn jadvali float16 da).
Matnni tayyorlash [gapiring](https://pypi.org/project/gapiring/) paketidan (MIT). Batafsil: [NOTICE](NOTICE).
