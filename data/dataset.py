"""Bilingual (Turkish + English) yes/no/unsure question dataset.

Labels:
    0 -> evet / yes
    1 -> hayır / no
    2 -> bilmiyorum / unsure (not a yes/no question, open-ended, or unknown)
"""

import random
import re

from model.normalize import normalize_text

LABEL_NAMES = {0: "evet/yes", 1: "hayır/no", 2: "bilmiyorum/unsure"}

# ---------------------------------------------------------------------------
# 1. Curated Turkish examples
# ---------------------------------------------------------------------------

_TR_YES = [
    # Günlük sorular (olumlu)
    "Hava güzel mi?",
    "Bugün hava güneşli mi?",
    "Yemek yedin mi?",
    "Kahvaltı yaptın mı?",
    "Sen öğrenci misin?",
    "Bu kitap senin mi?",
    "Bugün cumartesi mi?",
    "Kahve içer misin?",
    "Çay ister misin?",
    "Kitap okumayı sever misin?",
    "Sinemaya gidelim mi?",
    "Bu doğru mu?",
    "Sen robot musun?",
    "Su gerekli mi?",
    "Kapı açık mı?",
    "Lamba yanık mı?",
    "Telefonun var mı?",
    "Bilgisayarın var mı?",
    "Araban var mı?",
    "Köpeğin var mı?",
    "Kedin var mı?",
    "Çocuğun var mı?",
    "Kardeşin var mı?",
    "İşin var mı?",
    "Paran var mı?",
    "Zamanın var mı?",
    "Bana yardımcı olur musun?",
    "Bunu yapabilir misin?",
    "Bunu anlıyor musun?",
    "Biliyor musun?",
    "Görüyor musun?",
    "Duydun mu?",
    "Bunu beğendin mi?",
    "Bu gerçek mi?",
    "Bu önemli mi?",
    "Bu acil mi?",
    "Bu kolay mı?",
    "Bu ucuz mu?",
    "Bu yeni mi?",
    "Bu sıcak mı?",
    "Bu temiz mi?",
    "Bu güvenli mi?",
    "Bu sağlıklı mı?",
    "Bu lezzetli mi?",
    "Bu güzel mi?",
    "Sen mutlu musun?",
    "Sen hazır mısın?",
    "Sen burada mısın?",
    "Sen evli misin?",
    "Sen iyi misin?",
    "İyisin değil mi?",
    "Gelmek ister misin?",
    "Yarın buluşalım mı?",
    "Müziği beğendin mi?",
    "Film güzel miydi?",
    "Toplantıya katılacak mısın?",
    "Ödevini bitirdin mi?",
    "Sınavı geçtin mi?",
    "Ücretsiz mi?",
    "Ücretli mi?",
    "İnternet çalışıyor mu?",
    "Şarjın var mı?",
    "Adres doğru mu?",
    "Dosyayı kaydettin mi?",
    "Mesajımı aldın mı?",
    "Tatil güzel geçti mi?",
    "Spor yapıyor musun?",
    "Yüzmeyi biliyor musun?",
    "İngilizce konuşuyor musun?",
    "Türkçe anlıyor musun?",
    "Bunu onaylıyor musun?",
    "Kabul ediyor musun?",
    "Emin misin?",
    "Uygun musun?",
    "Müsait misin?",
    "Hazırlandı mı?",
    "Başlayalım mı?",
    "Devam edelim mi?",
    "Tekrar edeyim mi?",
    "Yardım lazım mı?",
    # Kısa olumlu ifadeler
    "Evet",
    "Evet.",
    "Evet, elbette",
    "Evet, tamam",
    "Evet, doğru",
    "Evet, isterim",
    "Evet, geliyorum",
    "Evet, hazırım",
    "Evet, biliyorum",
    "Evet, anladım",
    "Evet, kabul",
    "Olur",
    "Olur tabii",
    "Tamam",
    "Tamamdır",
    "Doğru",
    "Kesinlikle",
    "Kesinlikle evet",
    "Tabii ki",
    "Elbette",
    "Kabul ediyorum",
    "Onaylıyorum",
    "Eminim",
    "Peki",
    "Aynen",
    "Katılıyorum",
    "Haklısın",
    "Harika, olur",
    "İyi olur",
    "Olabilir, evet",
    "Aynen öyle",
    "Doğrudur",
    "Anlaştık",
    "Söz",
    "Varım",
    "Geliyorum",
    "Yapabilirim",
    "Biliyorum",
    "Anlıyorum",
    # Doğru genel kültür / olgusal sorular
    "Dünya yuvarlak mı?",
    "Güneş bir yıldız mıdır?",
    "Su sıfır derecede donar mı?",
    "Ankara Türkiye'nin başkenti mi?",
    "Bir yılda on iki ay var mı?",
    "Bir haftada yedi gün var mı?",
    "İstanbul Türkiye'de mi?",
    "İnsanların oksijene ihtiyacı var mı?",
    "Kedi bir hayvan mıdır?",
    "Elma bir meyve midir?",
    "Ateş sıcak mıdır?",
    "Buz soğuk mudur?",
    "Kar beyaz mıdır?",
    "Gece karanlık mıdır?",
    "Türkiye Avrupa ve Asya'da mı?",
    "Pi sayısı 3.14'e yakın mı?",
    "Bir saat altmış dakika mı?",
    "Bir dakika altmış saniye mi?",
    "Kuşlar kanatlı mıdır?",
    "Balıklar suda yaşar mı?",
]

_TR_NO = [
    # Günlük olumsuz sorular
    "Hava kötü mü?",
    "Yemek yemedin mi?",
    "Kahvaltı yapmadın mı?",
    "Sen öğrenci değil misin?",
    "Bu kitap senin değil mi?",
    "Bugün cumartesi değil mi?",
    "Kahve içmez misin?",
    "Çay istemez misin?",
    "Kitap okumayı sevmiyor musun?",
    "Sinemaya gitmek istemiyor musun?",
    "Bu doğru değil mi?",
    "Sen robot değil misin?",
    "Su gerekli değil mi?",
    "Kapı açık değil mi?",
    "Lamba yanık değil mi?",
    "Telefonun yok mu?",
    "Bilgisayarın yok mu?",
    "Araban yok mu?",
    "Köpeğin yok mu?",
    "Kedin yok mu?",
    "Çocuğun yok mu?",
    "Kardeşin yok mu?",
    "İşin yok mu?",
    "Paran yok mu?",
    "Zamanın yok mu?",
    "Bana yardım etmiyor musun?",
    "Bunu yapamıyor musun?",
    "Bunu anlamıyor musun?",
    "Bunu bilmiyor musun?",
    "Bunu görmüyor musun?",
    "Duymadın mı?",
    "Bunu beğenmedin mi?",
    "Bu gerçek değil mi?",
    "Bu önemli değil mi?",
    "Bu acil değil mi?",
    "Bu kolay değil mi?",
    "Bu ucuz değil mi?",
    "Bu yeni değil mi?",
    "Bu sıcak değil mi?",
    "Bu temiz değil mi?",
    "Bu güvenli değil mi?",
    "Bu sağlıklı değil mi?",
    "Bu lezzetli değil mi?",
    "Bu güzel değil mi?",
    "Sen mutlu değil misin?",
    "Sen hazır değil misin?",
    "Sen burada değil misin?",
    "Sen evli değil misin?",
    "Sen iyi değil misin?",
    "Gelmek istemiyor musun?",
    "Toplantıya katılmayacak mısın?",
    "Ödevini bitirmedin mi?",
    "Sınavı geçemedin mi?",
    "İnternet çalışmıyor mu?",
    "Şarjın yok mu?",
    "Adres doğru değil mi?",
    "Dosyayı kaydetmedin mi?",
    "Mesajımı almadın mı?",
    "Yüzmeyi bilmiyor musun?",
    "İngilizce konuşmuyor musun?",
    "Türkçe anlamıyor musun?",
    "Bunu onaylamıyor musun?",
    "Kabul etmiyor musun?",
    "Uygun değil misin?",
    "Müsait değil misin?",
    "Hazırlanmadı mı?",
    "Gelmedin mi?",
    "Gitmeyecek misin?",
    "Yapmayacak mısın?",
    "Yapmadın mı?",
    "Sevmiyor musun?",
    "İnanmıyor musun?",
    "Konuşmuyor musun?",
    "Yazmıyor musun?",
    "Okumuyor musun?",
    "Dinlemiyor musun?",
    "İzlemiyor musun?",
    "Oynamıyor musun?",
    "Çalışmıyor musun?",
    "Uyumuyor musun?",
    # Kısa olumsuz ifadeler
    "Hayır",
    "Hayır.",
    "Hayır, teşekkürler",
    "Hayır, yok",
    "Hayır, değil",
    "Hayır, istemiyorum",
    "Hayır, gelmiyorum",
    "Hayır, bilmiyorum",
    "Hayır, katılmıyorum",
    "Hayır, olmaz",
    "Yok",
    "Yok, teşekkürler",
    "Değil",
    "Olmaz",
    "Kabul etmiyorum",
    "Reddediyorum",
    "Kesinlikle hayır",
    "Tabii ki değil",
    "Asla",
    "Asla olmaz",
    "Hiç sanmıyorum",
    "Katılmıyorum",
    "Yanlış",
    "Doğru değil",
    "İstemiyorum",
    "Yapamam",
    "Gelmeyeceğim",
    "Mümkün değil",
    "Hiçbir şekilde",
    "Öyle değil",
    "Hiç yok",
    "Olamaz",
    "İmkansız",
    "Alakası yok",
    "Gerek yok",
    # Yanlış genel kültür / olgusal sorular
    "Dünya düz müdür?",
    "Güneş bir gezegen midir?",
    "Su yüz derecede donar mı?",
    "İstanbul Türkiye'nin başkenti mi?",
    "Bir yılda on ay var mı?",
    "Bir haftada beş gün var mı?",
    "Paris Türkiye'de mi?",
    "Kedi bir bitki midir?",
    "Elma bir sebze midir?",
    "Ateş soğuk mudur?",
    "Buz sıcak mıdır?",
    "Kar siyah mıdır?",
    "Gündüz karanlık mıdır?",
    "Bir saat yüz dakika mı?",
    "Bir dakika on saniye mi?",
    "Balıklar karada yaşar mı?",
    "İnsanlar uçabilir mi?",
    "Kışın kar sıcak olur mu?",
    "Ağaçlar konuşabilir mi?",
    "Taşlar canlı mıdır?",
]

_TR_UNSURE = [
    # Açık uçlu sorular (ne/nerede/nasıl/neden/kim/hangi/kaç)
    "Bu ne?",
    "Adın ne?",
    "Sen kimsin?",
    "Sen nerelisin?",
    "Hangi şehirde yaşıyorsun?",
    "Saat kaç?",
    "Tarih ne?",
    "Hangi aydayız?",
    "Bu hangi renk?",
    "Bu kime ait?",
    "Nerede?",
    "Nasıl gidilir?",
    "Ne zaman?",
    "Neden?",
    "Ne demek?",
    "Hangi dil?",
    "Kaç yaşındasın?",
    "Mesleğin ne?",
    "Hobin ne?",
    "En sevdiğin renk ne?",
    "En sevdiğin yemek ne?",
    "İçecek olarak ne istersin?",
    "Hangi kitabı okuyorsun?",
    "Hangi filmi izledin?",
    "Bu şarkının adı ne?",
    "Hangi oyunu oynuyorsun?",
    "Hangi uygulamayı kullanıyorsun?",
    "Web sitesi adresi ne?",
    "Adres ne?",
    "Telefon numaran ne?",
    "Şifre ne?",
    "Kod ne?",
    "Komut ne?",
    "İsim ne?",
    "Soyisim ne?",
    "Doğum tarihin ne?",
    "Doğum yerin ne?",
    "Vatandaşlığın ne?",
    "Hangi dili konuşuyorsun?",
    "Medeni durumun ne?",
    "Kaç çocuğun var?",
    "Eğitim durumun ne?",
    "Çalışma durumun ne?",
    "Maaşın ne kadar?",
    "Fiyatı ne kadar?",
    "Maliyeti ne?",
    "Bütçen ne kadar?",
    "Harcaman ne kadar?",
    "Vergi oranı ne?",
    "Ücreti ne kadar?",
    "Hava nasıl?",
    "Hava nasıl",
    "Nasılsın?",
    "Nasılsın",
    "Ne yapıyorsun?",
    "Ne yapıyorsun",
    "Ne düşünüyorsun?",
    "Kim geldi?",
    "Nereye gidiyorsun?",
    "Nasıl çalışıyor?",
    "Niçin böyle oldu?",
    "Hangisini tercih edersin?",
    "Kaç tane lazım?",
    "Ne kadar sürer?",
    "Toplantı ne zaman başlayacak?",
    "Otobüs saat kaçta geliyor?",
    "Yarın ne yapalım?",
    "Bu konuda fikrin ne?",
    "Hangi yoldan gidelim?",
    "Kim kazandı?",
    "Maç kaç kaç bitti?",
    "Haberlerde ne var?",
    "Film nasıl bitti?",
    "Sorun nedir?",
    "Çözüm ne?",
    "Bir sonraki adım ne?",
    "Nerede kaldın?",
    "Neden geç kaldın?",
    "Bunu nasıl çözeriz?",
    "Hangi marka daha iyi?",
    "Hangi renk yakışır?",
    "Ne zaman döneceksin?",
    "Burası neresi?",
    "Şu kim?",
    "Bu ne işe yarar?",
    # Belirsizlik / bilmiyorum ifadeleri
    "Bilmiyorum",
    "Bilmiyorum.",
    "Emin değilim",
    "Hiç emin değilim",
    "Belki",
    "Belki de",
    "Kesin bilmiyorum",
    "Fikrim yok",
    "Hiçbir fikrim yok",
    "Bilmiyorum, belki",
    "Şüpheliyim",
    "Biraz kararsızım",
    "Kararsızım",
    "Olabilir de olmayabilir de",
    "Duruma göre değişir",
    "Fark etmez",
    "Belli değil",
    "Henüz bilmiyorum",
    "Araştırmam lazım",
    "Kontrol etmeliyim",
    "Bakmam lazım",
    "Söylemek zor",
    "Tam olarak bilmiyorum",
    "Kısmen",
    "Ne evet ne hayır",
    "Muhtemelen ama emin değilim",
    "Tahmin edemem",
    "Aklımda değil",
    "Hatırlamıyorum",
    "Bilemiyorum",
    "Bakacağız",
    "Zaman gösterecek",
    "Bir fikrim yok",
    "Sanırım bilmiyorum",
    # Belirsiz / geleceğe dair veya öznel sorular
    "Yarın yağmur yağar mı?",
    "Bu yıl kar yağar mı?",
    "Gelecekte ne olacak?",
    "Sınav zor mu olacak?",
    "Bu iş tutar mı?",
    "Maçı kim kazanır?",
    "Altın yükselir mi?",
    "Dolar düşer mi?",
    "Uçak rötar yapar mı?",
    "O bana yazar mı?",
    # Selamlaşma / emir / soru olmayan cümleler
    "Merhaba",
    "Selam",
    "Günaydın",
    "İyi akşamlar",
    "Teşekkürler",
    "Rica ederim",
    "Görüşürüz",
    "Hoşça kal",
    "Lütfen yardım et",
    "Bana bir hikaye anlat",
    "Şarkı söyle",
    "Bugün pazartesi",
    "Hava çok güzel",
    "Kapıyı kapat",
    "Sessiz ol",
    "Buraya gel",
    "Biraz bekle",
    "Beni dinle",
    "Tekrar dene",
    "Hemen başla",
]

# ---------------------------------------------------------------------------
# 2. Curated English examples
# ---------------------------------------------------------------------------

_EN_YES = [
    # Daily yes questions
    "Is the weather nice?",
    "Is it sunny today?",
    "Did you eat?",
    "Did you have breakfast?",
    "Are you a student?",
    "Is this book yours?",
    "Is today Saturday?",
    "Do you drink coffee?",
    "Would you like some tea?",
    "Do you like reading books?",
    "Shall we go to the cinema?",
    "Is this correct?",
    "Are you a robot?",
    "Is water necessary?",
    "Is the door open?",
    "Is the light on?",
    "Do you have a phone?",
    "Do you have a computer?",
    "Do you have a car?",
    "Do you have a dog?",
    "Do you have a cat?",
    "Do you have children?",
    "Do you have siblings?",
    "Do you have a job?",
    "Do you have money?",
    "Do you have time?",
    "Can you help me?",
    "Can you do this?",
    "Do you understand this?",
    "Do you know?",
    "Do you see it?",
    "Did you hear?",
    "Did you like this?",
    "Is this real?",
    "Is this important?",
    "Is this urgent?",
    "Is this easy?",
    "Is this cheap?",
    "Is this new?",
    "Is this hot?",
    "Is this clean?",
    "Is this safe?",
    "Is this healthy?",
    "Is this tasty?",
    "Is this beautiful?",
    "Are you happy?",
    "Are you ready?",
    "Are you here?",
    "Are you married?",
    "Are you okay?",
    "Do you want to come?",
    "Shall we meet tomorrow?",
    "Did you like the music?",
    "Was the movie good?",
    "Will you join the meeting?",
    "Did you finish your homework?",
    "Did you pass the exam?",
    "Is it free?",
    "Does the internet work?",
    "Do you have battery left?",
    "Is the address correct?",
    "Did you save the file?",
    "Did you get my message?",
    "Did you enjoy your vacation?",
    "Do you play sports?",
    "Do you know how to swim?",
    "Do you speak English?",
    "Do you understand Turkish?",
    "Do you approve this?",
    "Do you accept?",
    "Are you sure?",
    "Are you available?",
    "Is it ready?",
    "Shall we start?",
    "Shall we continue?",
    "Should I repeat it?",
    "Do you need help?",
    "Do you believe it?",
    "Are you listening?",
    "Are you working?",
    # Short affirmative replies
    "Yes",
    "Yes.",
    "Yeah",
    "Yep",
    "Sure",
    "Okay",
    "OK",
    "Absolutely",
    "Certainly",
    "Of course",
    "Definitely",
    "I agree",
    "I accept",
    "Yes, sure",
    "Yeah, okay",
    "Absolutely yes",
    "Of course yes",
    "Indeed",
    "That's right",
    "Correct",
    "True",
    "Right",
    "You're right",
    "Sounds good",
    "Works for me",
    "I think so",
    "Yes, please",
    "Yes, I do",
    "Yes, I am",
    "Yes, I can",
    "Yes, I will",
    "Definitely yes",
    "Count me in",
    "I'm ready",
    "Confirmed",
    "Approved",
    # True factual questions
    "Is the Earth round?",
    "Is the Sun a star?",
    "Does water freeze at zero degrees Celsius?",
    "Is Ankara the capital of Turkey?",
    "Are there twelve months in a year?",
    "Are there seven days in a week?",
    "Is Istanbul in Turkey?",
    "Do humans need oxygen?",
    "Is a cat an animal?",
    "Is an apple a fruit?",
    "Is fire hot?",
    "Is ice cold?",
    "Is snow white?",
    "Is night dark?",
    "Is an hour sixty minutes?",
    "Is a minute sixty seconds?",
    "Do birds have wings?",
    "Do fish live in water?",
    "Is Paris the capital of France?",
    "Is Tokyo in Japan?",
]

_EN_NO = [
    # Daily negative questions
    "Is the weather bad?",
    "Did you not eat?",
    "Are you not a student?",
    "Is this book not yours?",
    "Is today not Saturday?",
    "Do you not drink coffee?",
    "Do you not like reading books?",
    "Do you not want to go to the cinema?",
    "Is this not correct?",
    "Are you not a robot?",
    "Is water not needed?",
    "Is the door not open?",
    "Is the light not on?",
    "Do you not have a phone?",
    "Do you not have a computer?",
    "Do you not have a car?",
    "Do you not have a dog?",
    "Do you not have a cat?",
    "Do you not have children?",
    "Do you not have siblings?",
    "Do you not have a job?",
    "Do you not have money?",
    "Do you not have time?",
    "Can you not help me?",
    "Can you not do this?",
    "Do you not understand this?",
    "Do you not know?",
    "Do you not see it?",
    "Did you not hear?",
    "Did you not like this?",
    "Is this not real?",
    "Is this not important?",
    "Is this not urgent?",
    "Is this not easy?",
    "Is this not cheap?",
    "Is this not new?",
    "Is this not hot?",
    "Is this not clean?",
    "Is this not safe?",
    "Is this not healthy?",
    "Is this not tasty?",
    "Is this not beautiful?",
    "Are you not happy?",
    "Are you not ready?",
    "Are you not here?",
    "Are you not married?",
    "Are you not okay?",
    "Did you not come?",
    "Will you not go?",
    "Will you not do it?",
    "Did you not do it?",
    "Do you not love it?",
    "Do you not believe it?",
    "Are you not speaking?",
    "Are you not writing?",
    "Are you not reading?",
    "Are you not listening?",
    "Are you not watching?",
    "Are you not playing?",
    "Are you not working?",
    "Are you not sleeping?",
    "Isn't it working?",
    "Don't you like it?",
    "Can't you come?",
    "Won't you help?",
    "Didn't you finish?",
    "Haven't you tried?",
    "Isn't it ready?",
    "Aren't you sure?",
    "Don't you have time?",
    "Isn't that wrong?",
    "Aren't you tired?",
    "Don't you agree?",
    "Isn't it cold?",
    "Won't it rain?",
    # Short negative replies
    "No",
    "No.",
    "Nope",
    "Nah",
    "Not really",
    "I disagree",
    "I don't think so",
    "Absolutely not",
    "Of course not",
    "No, nope",
    "No way",
    "I don't agree",
    "Not at all",
    "No, thank you",
    "Never",
    "False",
    "Incorrect",
    "Wrong",
    "No, I don't",
    "No, I'm not",
    "No, I can't",
    "No, I won't",
    "No, thanks",
    "I refuse",
    "I reject",
    "Definitely not",
    "Certainly not",
    "Impossible",
    "Not possible",
    "No chance",
    "I don't want to",
    "Negative",
    "None",
    "Not yet",
    "Hardly",
    # False factual questions
    "Is the Earth flat?",
    "Is the Sun a planet?",
    "Does water freeze at 100 degrees Celsius?",
    "Is Istanbul the capital of Turkey?",
    "Are there ten months in a year?",
    "Are there five days in a week?",
    "Is Paris in Turkey?",
    "Is a cat a plant?",
    "Is an apple a vegetable?",
    "Is fire cold?",
    "Is ice hot?",
    "Is snow black?",
    "Is noon dark?",
    "Is an hour one hundred minutes?",
    "Is a minute ten seconds?",
    "Do fish live on land?",
    "Can humans fly naturally?",
    "Are stones alive?",
    "Can trees talk?",
    "Is London in Germany?",
]

_EN_UNSURE = [
    # Open-ended WH questions
    "What is this?",
    "What is your name?",
    "Who are you?",
    "Where are you from?",
    "Which city do you live in?",
    "What time is it?",
    "What is the date?",
    "Which month is it?",
    "What color is this?",
    "Whose is this?",
    "Where?",
    "How do I get there?",
    "When?",
    "Why?",
    "What does it mean?",
    "Which language?",
    "How old are you?",
    "What is your job?",
    "What is your hobby?",
    "What is your favorite color?",
    "What is your favorite food?",
    "What drink would you like?",
    "Which book are you reading?",
    "Which movie did you watch?",
    "What is this song called?",
    "What game are you playing?",
    "Which app do you use?",
    "What is the website?",
    "What is the address?",
    "What is the phone number?",
    "What is the password?",
    "What is the code?",
    "What is the command?",
    "What is the surname?",
    "What is the birth date?",
    "What is the birth place?",
    "What is the citizenship?",
    "What is the marital status?",
    "How many children do you have?",
    "What is your education?",
    "What is your work status?",
    "What is the income?",
    "What is the salary?",
    "What is the price?",
    "What is the cost?",
    "What is the budget?",
    "What is the expense?",
    "What is the profit?",
    "What is the loss?",
    "What is the interest rate?",
    "How is the weather?",
    "How is the weather",
    "How are you?",
    "How are you",
    "What are you doing?",
    "What are you doing",
    "What do you think?",
    "Who arrived?",
    "Where are you going?",
    "How does it work?",
    "Why did this happen?",
    "Which one do you prefer?",
    "How many do we need?",
    "How long will it take?",
    "When does the meeting start?",
    "What time does the bus arrive?",
    "What should we do tomorrow?",
    "What is your opinion on this?",
    "Which road should we take?",
    "Who won?",
    "What was the final score?",
    "What is in the news?",
    "How did the movie end?",
    "What is the problem?",
    "What is the solution?",
    "What is the next step?",
    "Where were you?",
    "Why are you late?",
    "How can we fix this?",
    "Which brand is better?",
    "Which color suits me?",
    "When will you return?",
    "Where is this place?",
    "Who is that?",
    "What is this used for?",
    # Uncertainty replies
    "I don't know",
    "I don't know.",
    "Not sure",
    "I'm not sure",
    "Maybe",
    "Perhaps",
    "I have no idea",
    "Unsure",
    "Could be",
    "I don't know, maybe",
    "Not really sure",
    "I am unsure",
    "I have no clue",
    "It depends",
    "Hard to say",
    "Who knows",
    "I'm undecided",
    "I can't tell",
    "Not certain",
    "Doubtful",
    "Uncertain",
    "I haven't decided",
    "Let me check",
    "I need to think",
    "Wait and see",
    "Hard to tell",
    "No idea",
    "I'm not certain",
    "Possibly",
    "Neither yes nor no",
    "Partially",
    "Somewhat",
    "I forgot",
    "I don't remember",
    "Beats me",
    # Uncertain future / speculative questions
    "Will it rain tomorrow?",
    "Will it snow this year?",
    "What will happen in the future?",
    "Will the exam be hard?",
    "Will this business succeed?",
    "Who will win the match?",
    "Will gold go up?",
    "Will the flight be delayed?",
    # Greetings / commands / statements (not yes/no)
    "Hello",
    "Hi",
    "Good morning",
    "Good evening",
    "Thank you",
    "You're welcome",
    "Goodbye",
    "See you later",
    "Please help me",
    "Tell me a story",
    "Sing a song",
    "Today is Monday",
    "The weather is nice",
    "Close the door",
    "Be quiet",
    "Come here",
    "Wait a second",
    "Listen to me",
    "Try again",
    "Start now",
]

# ---------------------------------------------------------------------------
# 3. Programmatic adjective/noun & math generators (deterministic)
# ---------------------------------------------------------------------------

# Extra curated coverage. The curated lists alone are dominated by template-like
# yes/no questions, which makes the model guess "yes" for almost anything. These
# blocks add short colloquial answers, tagged statements, work/tech phrasing and
# negative polarity items, which are the patterns real users actually type.
_TR_YES_EXTRA = [
    # Kısa günlük onaylar
    "Oldu", "Aynen öyle oldu", "Böyle", "Evet böyle",
    "Evet öyle", "Öyle", "Süper", "Harika", "Güzel", "Mükemmel",
    "Anlaştık, tamam", "Tamamdır, başla", "Olur, bekliyorum", "Uygun",
    "Evet katılıyorum", "Evet aynen", "Bende de var", "Biliyordum",
    "Doğru söylemişsin", "Aklımda da aynı", "Kesinlikle öyle",
    "Yanlış değil", "İmkânsız değil", "Kötü değil",
    # Şık/teknik onaylar
    "Sunucu çalışıyor mu?",
    "Veritabanı bağlı mı?",
    "Bağlantı kuruldu mu?",
    "Derleme başarılı mı?",
    "Test geçti mi?",
    "Yedek alındı mı?",
    "Güncelleme yüklendi mi?",
    "E-posta gönderildi mi?",
    "Dosya indirildi mi?",
    "Şifre doğru mu?",
    "Yetkin var mı?",
    "Kayıt tamamlandı mı?",
    "Sipariş onaylandı mı?",
    "Para geçti mi?",
    "Fatura hazır mı?",
    "Rapor bitti mi?",
    "Toplantı bitti mi?",
    "Sıra bende mi?",
    "Bugün izin mi?",
    # Olumlu olgusal sorular
    "Dünya Güneş'in etrafında döner mi?",
    "Suyun formülü H2O mudur?",
    "İnsanlar memeli midir?",
    "Ahtapot bir balık mıdır?",
    "Python bir programlama dili midir?",
    "Türkiye'nin başkenti Ankara mıdır?",
    "İzmir Ege'de midir?",
    "Bir gün yirmi dört saat midir?",
    "Su 100 derecede kaynar mı?",
    "Dondurucu soğuk mudur?",
    "Cam kırılgan mıdır?",
    "Altın değerli bir metal midir?",
    "Python ile yazabilirim mi?",
    "Bilgisayar elektrik kullanır mı?",
    "Araba tekerlekli midir?",
    "Kuşlar uçabilir mi?",
    "Balıklar solungaçla solur mu?",
    "Bitkiler fotosentez yapar mı?",
    "Ses hava ile iletilir mi?",
    "Işık hızlı mıdır?",
]

_EN_YES_EXTRA = [
    # Short colloquial affirmatives
    "Done", "Got it", "Sounds right", "All good", "That works",
    "Fine by me", "Go ahead", "Bring it on", "Deal", "Agreed",
    "Yes exactly", "That's it", "Exactly", "Perfect", "Great",
    "Nice", "Awesome", "Cool", "No problem", "You got it",
    "I'm in", "Let's do it", "Send it", "Confirmed yes",
    "Not wrong", "Not impossible", "Not bad",
    # Work / technical confirmations
    "Is the server running?",
    "Is the database connected?",
    "Is the build successful?",
    "Did the tests pass?",
    "Was the backup taken?",
    "Is the update installed?",
    "Was the email sent?",
    "Is the file downloaded?",
    "Is the password correct?",
    "Do you have permission?",
    "Is the record saved?",
    "Was the order confirmed?",
    "Did the payment go through?",
    "Is the invoice ready?",
    "Is the report done?",
    "Is the meeting over?",
    "Is it my turn?",
    "Am I on leave today?",
    # Positive factual questions
    "Does the Earth orbit the Sun?",
    "Is the formula of water H2O?",
    "Are humans mammals?",
    "Is Python a programming language?",
    "Is London the capital of England?",
    "Does a day have twenty four hours?",
    "Does water boil at 100 degrees Celsius?",
    "Is a fridge cold?",
    "Is glass fragile?",
    "Is gold a valuable metal?",
    "Does a computer use electricity?",
    "Does a car have wheels?",
    "Do birds fly?",
    "Do fish breathe with gills?",
    "Do plants photosynthesize?",
    "Is sound transmitted through air?",
    "Is light fast?",
    "Is ice frozen water?",
    "Is the Sun brighter than the Moon?",
    "Do bees make honey?",
]

_TR_NO_EXTRA = [
    # Kısa günlük olumsuzlar
    "Yok böyle", "Olmadı", "Berbat", "İyi değil",
    "Hiç güzel değil", "Pek değil", "Fena değil ama hayır", "Geçer ama hayır",
    "Böyle olmaz", "Beklemedim", "Katılmıyorum malesef", "Bana uymuyor",
    "Yanlış anladın", "Sözleşmedik", "Bende yok",
    "Olsaydı haberin olurdu", "Kesinlikle hayır",
    # Şık/teknik olumsuzlar
    "Sunucu çalışmıyor mu?",
    "Veritabanı bağlı değil mi?",
    "Bağlantı kurulmadı mı?",
    "Derleme başarısız mı?",
    "Test geçmedi mi?",
    "Yedek alınmadı mı?",
    "Güncelleme yüklenmedi mi?",
    "E-posta gönderilmedi mi?",
    "Dosya indirilmedi mi?",
    "Şifre yanlış mı?",
    "Yetkin yok mu?",
    "Kayıt tamamlanmadı mı?",
    "Sipariş onaylanmadı mı?",
    "Para geçmedi mi?",
    "Fatura hazır değil mi?",
    "Rapor bitmedi mi?",
    "Sıra bende değil mi?",
    # Yanlış olgusal sorular
    "Dünya Ay'ın etrafında döner mi?",
    "Suyun formülü CO2 midir?",
    "Balinalar balık mıdır?",
    "Yarasa bir kuş mudur?",
    "JavaScript bir programlama dili değildir mi?",
    "Türkiye'nin başkenti İzmir midir?",
    "Bir gün on iki saat midir?",
    "Su 10 derecede kaynar mı?",
    "Cam esnek midir?",
    "Plastik değerli bir metal midir?",
    "Bilgisayar elektrik kullanmaz mı?",
    "Ağaçlar hayvan mıdır?",
    "Bitkiler solungaçla solur mu?",
    "Ses uzayda hava gibi iletilir mi?",
    "Işık çok yavaş mıdır?",
]

_EN_NO_EXTRA = [
    # Short colloquial negatives
    "Not like that", "It failed", "Terrible", "Nothing good",
    "Not really good", "Doesn't work for me", "Not agreed", "I wasn't expecting that",
    "You got it wrong", "We never agreed", "I don't have it", "Bad quality",
    "Definitely no", "Not for me", "Wrong answer",
    "Incorrect", "Impossible", "Bad",
    # Work / technical negatives
    "Is the server down?",
    "Is the database disconnected?",
    "Did the connection fail?",
    "Did the build fail?",
    "Did the tests fail?",
    "Was the backup skipped?",
    "Is the update missing?",
    "Was the email not sent?",
    "Is the password wrong?",
    "Do you lack permission?",
    "Is the record unsaved?",
    "Was the order cancelled?",
    "Did the payment fail?",
    "Is the invoice incomplete?",
    "Is the report unfinished?",
    "Is it not my turn?",
    # False factual questions
    "Does the Earth orbit the Moon?",
    "Is the formula of water CO2?",
    "Are whales fish?",
    "Is a bat a bird?",
    "Is London the capital of France?",
    "Does a day have twelve hours?",
    "Does water boil at 10 degrees Celsius?",
    "Is glass elastic?",
    "Is plastic a precious metal?",
    "Are trees animals?",
    "Do fish have lungs?",
    "Is light very slow?",
    "Is ice dry?",
    "Does the Moon produce its own light?",
    "Do spiders have six legs?",
]

_TR_UNSURE_EXTRA = [
    # Ne/nerede/nasıl varyasyonları
    "Bu dosya ne açıyor?",
    "Kim yazdı bunu?",
    "Kaç tane var?",
    "Hangi gün?",
    "Kaç dakika?",
    "Ne kadar uzak?",
    "Bu neye benzer?",
    "Nereden alırım?",
    "Kimse bilmiyor mu?",
    "Kontrol edebilir misin?",
    "Biraz araştıracağım",
    "Sonradan bakayım",
    "Emin olmak için bekliyorum",
    "Tekrarda netleşir",
    "Söylense de söylenmese de",
    "İki uca between",
    "Bilgi yok bende", "Bilmiyordum ki",
    "Kaynak bulamadım",
    "Yanıtı bilmiyorum ama",
    "Tam emin olamadım",
    "iki uç arasında",
    "Telefonum yok mu",
    "Araban yok mu",
    "Şarjın yok mu",
    "Zamanın yok mu",
    "Paran yok mu",
    "Yetkin yok mu",
    "Kaynak yok mu",
    "İzin yok mu",
    "Bilgi yok mu",
    "Cevap yok mu",
    "Kapı açık değil mi",
    "Lamba yanık değil mi",
    "Dosya kayıtlı değil mi",
    "Bu doğru değil mi",
    "Bu gerçek değil mi",
    "Sunucu çalışıyor değil mi",
    "Test geçti değil mi",
    "Güncelleme geldi değil mi",
]

_EN_UNSURE_EXTRA = [
    "Which file opens this?",
    "Who wrote this?",
    "How many are there?",
    "Which day?",
    "How many minutes?",
    "How far is it?",
    "What does it look like?",
    "Where can I get one?",
    "Can you check it?",
    "I will look it up later",
    "I have to research that",
    "Not enough information",
    "I could not verify it",
    "No data available",
    "It varies",
    "Impossible to say",
    "Ask someone else",
    "Neither option is clear",
    "I don't know", "I don't know.", "I do not know",
    "I am not sure", "I'm not sure",
]

# Negated question particle in English: "Do you not have X?" expects hayır/no,
# because the statement itself is negative.
_EN_NO_NEG = [
    "Do you not have a phone?",
    "Do you not have time?",
    "Do you not have money?",
    "Is this not correct?",
    "Is this not real?",
    "Is the door not open?",
    "Is the light not on?",
    "Was the file not saved?",
    "Did the test not pass?",
    "Is the server not running?",
    "Do you not agree?",
    "Are you not ready?",
]

# Short adjective questions. The model used to answer "evet" to any "Are you X?"
# regardless of the adjective's polarity, so both polarities are enumerated.
_ADJ_TEMPLATES = [
    ("ready", 0), ("not ready", 1),
    ("sure", 0), ("unsure", 1), ("not sure", 1),
    ("happy", 0), ("unhappy", 1),
    ("available", 0), ("unavailable", 1),
    ("done", 0), ("unfinished", 1),
    ("saved", 0), ("unsaved", 1),
    ("agreed", 0), ("disagreeing", 1),
    ("correct", 0), ("incorrect", 1),
    ("listening", 0), ("sleeping", 1),
    ("approved", 0), ("rejected", 1),
    ("finished", 0), ("incomplete", 1),
]

_ADJ_LANG_TEMPLATES = [
    ("Sen {adj} mısın?", "{adj}"),
    ("Bu {adj} mi?", "{adj}"),
]

_ADJ_WORDS = {
    "tr": [("hazır", 0), ("hazır değil", 1), ("emin", 0), ("emin değil", 1),
           ("mutlu", 0), ("mutsuz", 1), ("uygun", 0), ("uygun değil", 1),
           ("bitti", 0), ("bitmedi", 1), ("kayıtlı", 0), ("kayıtsız", 1),
           ("doğru", 0), ("yanlış", 1), ("açık", 0), ("kapalı", 1)],
    "en": _ADJ_TEMPLATES,
}

_EN_ADJ_NEG = [
    "Do you not know?",
    "Do you not see it?",
    "Did you not finish?",
    "Isn't it ready?",
    "Aren't you sure?",
    "Don't you agree?",
]

_EXTRA_QA = [
    ("Hava dışarıda çok güzel mi?", 0),
    ("Hava bugün çok güzel görünüyor mu?", 0),
    ("Bir günde 24 saat var mı?", 0),
    ("Bir dakikada altmış saniye var mı?", 0),
    ("Bir saate altmış dakika var mı?", 0),
    ("Bir haftaya yedi gün var mı?", 0),
    ("Balıklar suda yaşar mı?", 0),
    ("Kediler memeli midir?", 0),
    ("İnsanlar için oksijen şart mı?", 0),
    ("Bir köpek memeli midir?", 0),
    ("Kuşlar kanatlı mıdır?", 0),
    ("İnsanlar iki bacakla yürür mü?", 0),
    ("Su 100 derecede buharlaşır mı?", 0),
    ("Su sıfır derecede donar mı?", 0),
    ("Güneş ışığı ile dünyayı aydınlatır mı?", 0),
    ("Ay Dünya'nın etrafında döner mi?", 0),
    ("Dünya Güneş'in etrafında döner mi?", 0),
    ("Su H2O'nun formülüne sahiptir mi?", 0),
    ("Python bir yazılım dilidir mi?", 0),
    ("İstanbul Türkiye'de bir şehir mi?", 0),
    ("Ankara Türkiye'nin başkenti mi?", 0),
    ("İzmir Ege Bölgesi'nde mi?", 0),
    ("Bir ay ortalama 30 gün sürür mü?", 0),
    ("Güneş bir yıldız mıdır?", 0),
    ("Dünya yuvarlak mıdır?", 0),
    ("Su katı, sıvı ve gaz hâlinde bulunabilir mi?", 0),
    ("İnsanlar memeliler midir?", 0),
    ("Su yüz derecede donar mı?", 1),
    ("Ankara Fransa'nın başkenti mi?", 1),
    ("Dünya düz müdür?", 1),
    ("Güneş bir gezegen mi?", 1),
    ("İstanbul Fransa'da midir?", 1),
    ("Bir günde 100 saat var mı?", 1),
    ("Kediler kuş mıdır?", 1),
    ("Ay bir taştır mı?", 1),
    ("Su sıfır derecede kaynar mı?", 1),
    ("İnsanlar nefes almak zorunda değil mi?", 1),
    ("Python bir sebze mi?", 1),
    ("Balıklar karada yaşar mı?", 1),
    ("Ahtapot bir balık mıdır?", 1),
    ("Bir günde 48 saat bulunur mu?", 1),
    ("Bir saate 100 dakika var mı?", 1),
    ("İstanbul Tayland'da mı?", 1),
    ("Güneş bir uydu mudur?", 1),
    ("Dünya düz bir yüz müdür?", 1),
    ("Su 200 derecede erir mi?", 1),
    ("Telefonun evde yok mudur?", 1),
    ("Bu bilgi şu an doğru değil mi?", 1),
    ("Bu kapı şu an açık değil mi?", 1),
    ("Hava dışarıda çok güzel mi?", 0),
    ("Telefonun şu anda var mı?", 0),
    ("Saat şu an kaç?", 2),
    ("Ne yapıyorsun şu an?", 2),
    ("Adım ne?", 2),
    ("Bir tahmin yap", 2),
    ("Soruyu anlamadım", 2),
    ("Bu soruya yanıt veremem", 2),
    ("????", 2),
    ("........", 2),
    ("Bugün hava güzeldi.", 2),
    ("Su 100 derecede kaynar sanıyorum.", 2),
    ("Yer dairesi yuvarlaktır, sanıyorum.", 2),
    ("Ne yapalım yarın?", 2),
    ("Bu nasıl çalışıyor?", 2),
    ("Hava yarın nasıl olacak?", 2),
    ("Is our planet Earth spherical?", 0),
    ("Does the Sun consist mainly of gas?", 0),
    ("Can human life continue without oxygen?", 1),
    ("Is Tokyo located in Japan?", 0),
    ("Do fish live in oceans?", 0),
    ("Is a dog a warm-blooded animal?", 0),
    ("Does the Moon go around the Earth?", 0),
    ("Is 10 bigger than 5?", 0),
    ("Is water made of hydrogen and oxygen?", 0),
    ("Is the Earth round?", 0),
    ("Is the Sun a star?", 0),
    ("Do humans need oxygen?", 0),
    ("Is Paris the capital of France?", 0),
    ("Do birds have wings?", 0),
    ("Is the planet Earth flat?", 1),
    ("Is the Sun a planet?", 1),
    ("Is Tokyo in China?", 1),
    ("Do fish live on land?", 1),
    ("Is a dog a reptile?", 1),
    ("Is the Moon a star?", 1),
    ("Is 2+2 equal to 5?", 1),
    ("Is 10 less than 5?", 1),
    ("Is Paris in Germany?", 1),
    ("Do birds have gills?", 1),
    ("Is the Earth flat?", 1),
    ("What is your complete name?", 2),
    ("What time is it?", 2),
    ("Why is the sky blue?", 2),
    ("Give me a joke.", 2),
    ("Which team won the game?", 2),
    ("How can I bake a cake?", 2),
    ("What is the meaning of existence?", 2),
    ("Where will you be tomorrow?", 2),
    ("The Earth is round I think.", 2),
    ("Su 0 derecede katı hâle gelir mi?", 0),
    ("Su 100 derecede buharlaşır mı?", 0),
    ("Balıklar okyanuslarda yaşar mı?", 0),
    ("Balıklar denizlerde yaşar mı?", 0),
    ("Bir köpek sıcak kanlı hayvan mıdır?", 0),
    ("Bir kedi memeli midir?", 0),
    ("Ay dünyanın etrafında dönüyor mu?", 0),
    ("Ay bir uydu mu?", 0),
    ("Su 50 derecede donar mı?", 1),
    ("Su 150 derecede donar mı?", 1),
    ("Su -50 derecede kaynar mı?", 1),
    ("Su 0 derecede buharlaşır mı?", 1),
    ("Su 200 derecede donar mı?", 1),
    ("Ankara İtalya'nın başkenti midir?", 1),
    ("Ankara Almanya'nın başkenti midir?", 1),
    ("Kediler sürüngen mi?", 1),
    ("Kediler böcek mi?", 1),
    ("Ay bir yıldız mıdır?", 1),
    ("Python bir bitki midir?", 1),
    ("Bir günde 25 saat var mı?", 1),
    ("Bir haftada 10 gün var mı?", 1),
    ("Are dogs warm-blooded animals?", 0),
    ("Are cats mammals?", 0),
    ("Is the Moon a natural satellite?", 0),
    ("Is the Moon a planet?", 1),
    ("Are dogs reptiles?", 1),
    ("Are cats reptiles?", 1),
    ("Is water solid at room temperature?", 1),
    ("Does water boil at 50 degrees Celsius?", 1),
    ("Does water freeze at 150 degrees Celsius?", 1),
]

# Factual triplets: (true TR question, false TR question, true EN question,
# false EN question, negated EN question). Explicit questions avoid fragile
# Turkish copula stripping and keep the polarity labels unambiguous.
_FACT_QA = [
    ("Dünya yuvarlak mıdır?", "Dünya düz bir yüzey midir?",
     "Is the Earth round?", "Is the Earth flat?", "Is the Earth not round?"),
    ("Dünya Güneş etrafında döner mi?", "Dünya Ay etrafında döner mi?",
     "Does the Earth orbit the Sun?", "Does the Earth orbit the Moon?",
     "Does the Earth not orbit the Sun?"),
    ("Ay Dünya etrafında döner mi?", "Ay Güneş etrafında döner mi?",
     "Does the Moon orbit the Earth?", "Does the Moon orbit the Sun?",
     "Does the Moon not orbit the Earth?"),
    ("Güneş bir yıldız mıdır?", "Güneş bir gezegen midir?",
     "Is the Sun a star?", "Is the Sun a planet?", "Is the Sun not a star?"),
    ("Su yüz derecede kaynar mı?", "Su on derecede kaynar mı?",
     "Does water boil at 100 degrees Celsius?", "Does water boil at 10 degrees Celsius?",
     "Does water not boil at 100 degrees Celsius?"),
    ("Su sıfır derecede donar mı?", "Su elli derecede donar mı?",
     "Does water freeze at 0 degrees Celsius?", "Does water freeze at 50 degrees Celsius?",
     "Does water not freeze at 0 degrees Celsius?"),
    ("Su hidrojen ve oksijenden oluşur mu?", "Su karbondioksitten oluşur mu?",
     "Is water made of hydrogen and oxygen?", "Is water made of carbon dioxide?",
     "Is water not made of hydrogen and oxygen?"),
    ("Bir gün yirmi dört saat midir?", "Bir gün on iki saat midir?",
     "Does a day have 24 hours?", "Does a day have 12 hours?",
     "Does a day not have 24 hours?"),
    ("Bir saat altmış dakika mıdır?", "Bir saat yüz dakika mıdır?",
     "Does an hour have 60 minutes?", "Does an hour have 100 minutes?",
     "Does an hour not have 60 minutes?"),
    ("Bir dakika altmış saniye midir?", "Bir dakika on saniye midir?",
     "Does a minute have 60 seconds?", "Does a minute have 10 seconds?",
     "Does a minute not have 60 seconds?"),
    ("Bir hafta yedi gün müdür?", "Bir hafta beş gün müdür?",
     "Does a week have 7 days?", "Does a week have 5 days?",
     "Does a week not have 7 days?"),
    ("Bir yıl on iki ay mıdır?", "Bir yıl on ay mıdır?",
     "Does a year have 12 months?", "Does a year have 10 months?",
     "Does a year not have 12 months?"),
    ("Ankara Türkiye'nin başkenti midir?", "İstanbul Türkiye'nin başkenti midir?",
     "Is Ankara the capital of Turkey?", "Is Istanbul the capital of Turkey?",
     "Is Ankara not the capital of Turkey?"),
    ("İstanbul Türkiye'de midir?", "İstanbul Almanya'da mıdır?",
     "Is Istanbul in Turkey?", "Is Istanbul in Germany?",
     "Is Istanbul not in Turkey?"),
    ("Paris Fransa'nın başkenti midir?", "Paris Almanya'nın başkenti midir?",
     "Is Paris the capital of France?", "Is Paris the capital of Germany?",
     "Is Paris not the capital of France?"),
    ("Tokyo Japonya'da mıdır?", "Tokyo Çin'de midir?",
     "Is Tokyo in Japan?", "Is Tokyo in China?", "Is Tokyo not in Japan?"),
    ("Kediler memeli midir?", "Kediler sürüngen midir?",
     "Are cats mammals?", "Are cats reptiles?", "Are cats not mammals?"),
    ("Köpekler memeli midir?", "Köpekler sürüngen midir?",
     "Are dogs mammals?", "Are dogs reptiles?", "Are dogs not mammals?"),
    ("İnsanlar memeli midir?", "İnsanlar sürüngen midir?",
     "Are humans mammals?", "Are humans reptiles?", "Are humans not mammals?"),
    ("Balıklar suda yaşar mı?", "Balıklar karada yaşar mı?",
     "Do fish live in water?", "Do fish live on land?",
     "Do fish not live in water?"),
    ("Balıklar solungaçla mı solunur?", "Balıklar akciğerle mi solunur?",
     "Do fish breathe with gills?", "Do fish breathe with lungs?",
     "Do fish not breathe with gills?"),
    ("Kuşların kanatları var mıdır?", "Kuşların solungaçları var mıdır?",
     "Do birds have wings?", "Do birds have gills?",
     "Do birds not have wings?"),
    ("İnsanlar oksijene ihtiyaç duyar mı?", "İnsanlar oksijene ihtiyaç duymaz mı?",
     "Do humans need oxygen?", "Do humans not need oxygen?",
     "Do humans not need oxygen?"),
    ("Bitkiler fotosentez yapar mı?", "Bitkiler fotosentez yapmaz mı?",
     "Do plants photosynthesize?", "Do plants not photosynthesize?",
     "Do plants not photosynthesize?"),
    ("Python bir programlama dili midir?", "Python bir sebze midir?",
     "Is Python a programming language?", "Is Python a vegetable?",
     "Is Python not a programming language?"),
    ("Ses havada yayılır mı?", "Ses suda yayılmaz mı?",
     "Does sound travel through air?", "Does sound not travel through air?",
     "Does sound not travel through air?"),
    ("Işık hızlı mıdır?", "Işık çok yavaş mıdır?",
     "Is light fast?", "Is light very slow?", "Is light not fast?"),
    ("Altın değerli bir metal midir?", "Altın değersiz bir plastik midir?",
     "Is gold a valuable metal?", "Is gold a cheap plastic?",
     "Is gold not a valuable metal?"),
    ("Ateş sıcak mıdır?", "Ateş soğuk mudur?",
     "Is fire hot?", "Is fire cold?", "Is fire not hot?"),
    ("Buz soğuk mudur?", "Buz sıcak mıdır?",
     "Is ice cold?", "Is ice hot?", "Is ice not cold?"),
    ("Kar beyaz mıdır?", "Kar siyah mıdır?",
     "Is snow white?", "Is snow black?", "Is snow not white?"),
    ("Gece karanlık mıdır?", "Gece aydınlık mıdır?",
     "Is night dark?", "Is night bright?", "Is night not dark?"),
]

# Extra hard cases: long noisy sentences (so the model still reads the actual
# question instead of assuming unsure when the text is long), `NOT`-style
# English negation, and plain statements that are not yes/no questions.
_EXTRA_HARD = [
    # Uzun cümleler: soru işareti cümlenin sonunda kalıyor.
    ("Dünyanın şekli ünlü bilim insanları tarafından yapılan ölçümlerle defalarca ispatlanmış olmasına rağmen yine de dünya yuvarlak mıdır?", 0),
    ("Bir günün kaç saat olduğu ve saatlerin nasıl okunacağı anlatıldıktan sonra tekrar soruyorum bu arada bir gün yirmi dört saat midir?", 0),
    ("Sabah kalktım hava bulutsuz çok güzel görünüyordu ve yine de içimden şunu sormak istiyorum bugün hava güzel mi?", 0),
    ("Uzun bir gün geçirdim ve telefonum hiç çalmadı ama merak ettiğim için soruyorum telefonun şu anda yok mu?", 1),
    ("Bu uzun metin merak edilen soruyu sormak için yazılmıştır ve soru şudur şu an saat kaç?", 2),
    ("The Earth is round and this sentence is intentionally very long so that it exceeds the tokenizer limit completely but the question stays the same is the Earth round?", 0),
    ("Ortalama bir günde kaç saat olduğu herkese öğretildi ama yine de sormak istiyorum bir dakika altmış saniye midir?", 0),
    ("Bugün çok yorucu bir gün geçirdim ve bu uzun cümlenin sonunda sormak istediğim soru şudur akşam yemeği yedin mi?", 0),
    # İngilizce NOT ile vurgulanmış olumsuzluk.
    ("Is the Earth NOT round?", 1),
    ("Is the Sun NOT a star?", 1),
    ("Do fish NOT live in water?", 1),
    ("Is Paris NOT the capital of France?", 1),
    ("Do humans NOT need oxygen?", 1),
    ("Are birds NOT animals?", 1),
    ("Is the Earth NOT flat?", 0),
    ("Is water NOT made of hydrogen and oxygen?", 0),
    # Soru olmayan düz cümleler (bilmiyorum).
    ("Hava bugün güzeldi.", 2),
    ("Dün hava güzeldi.", 2),
    ("Su 100 derecede kaynar sanıyorum.", 2),
    ("Dünya yuvarlaktır bence.", 2),
    ("Ankara Türkiye'nin başkenti olabilir.", 2),
    ("Bu bir soru değil sadece bir cümle.", 2),
    ("Bu paragraf bir çıkarımdan ibarettir.", 2),
    ("Su 100 derecede kaynar diye düşünüyorum.", 2),
    ("The Earth is round I think.", 2),
    ("The Earth is round.", 2),
    ("Water boils at 100 degrees.", 2),
    ("Ankara is the capital of Turkey.", 2),
    ("I heard the weather is nice today.", 2),
]


def _generate_fact_examples() -> list:
    """Expand the factual table with polarity and particle variants."""
    examples = []
    store = {}
    for tr_true, tr_false, en_true, en_false, en_neg in _FACT_QA:
        _add_unique(store, examples, tr_true, 0)
        _add_unique(store, examples, tr_false, 1)
        _add_unique(store, examples, en_true, 0)
        _add_unique(store, examples, en_false, 1)
        _add_unique(store, examples, en_neg, 1)
        # Turkish negated copula: "... değil mi?" flips the polarity. Turkish
        # vowel harmony fixes the particle after "değil" to "mi", so only that
        # form is emitted (wrong particles would teach broken Turkish).
        stem_true = tr_true.rstrip("?").split()
        stem_false = tr_false.rstrip("?").split()
        if len(stem_true) > 1:
            _add_unique(store, examples,
                        " ".join(stem_true[:-1]) + " değil mi?", 1)
        if len(stem_false) > 1:
            _add_unique(store, examples,
                        " ".join(stem_false[:-1]) + " değil mi?", 0)
    return examples


# ---------------------------------------------------------------------------
# 3. Programmatic adjective/noun & math generators (deterministic)
# ---------------------------------------------------------------------------

_TR_ADJ_PAIRS = [
    ("önemli", "önemsiz"),
    ("acil", "aciliyet gerektirmeyen"),
    ("zor", "kolay"),
    ("ucuz", "pahalı"),
    ("yeni", "eski"),
    ("büyük", "küçük"),
    ("uzun", "kısa"),
    ("sıcak", "soğuk"),
    ("açık", "kapalı"),
    ("dolu", "boş"),
    ("temiz", "kirli"),
    ("güvenli", "tehlikeli"),
    ("sağlıklı", "sağlıksız"),
    ("lezzetli", "lezzetsiz"),
    ("güzel", "çirkin"),
    ("doğru", "yanlış"),
    ("hızlı", "yavaş"),
    ("ağır", "hafif"),
    ("erken", "geç"),
    ("yakın", "uzak"),
    ("aktif", "pasif"),
    ("uygun", "uygunsuz"),
    ("mümkün", "imkansız"),
    ("gerekli", "gereksiz"),
    ("faydalı", "zararlı"),
]

_EN_ADJ_PAIRS = [
    ("important", "unimportant"),
    ("urgent", "non-urgent"),
    ("hard", "easy"),
    ("cheap", "expensive"),
    ("new", "old"),
    ("big", "small"),
    ("long", "short"),
    ("hot", "cold"),
    ("open", "closed"),
    ("full", "empty"),
    ("clean", "dirty"),
    ("safe", "dangerous"),
    ("healthy", "unhealthy"),
    ("tasty", "tasteless"),
    ("beautiful", "ugly"),
    ("correct", "incorrect"),
    ("fast", "slow"),
    ("heavy", "light"),
    ("early", "late"),
    ("near", "far"),
    ("active", "passive"),
    ("suitable", "unsuitable"),
    ("possible", "impossible"),
    ("necessary", "unnecessary"),
    ("useful", "harmful"),
]

_TR_NOUNS_FOR_WH = [
    "kitap", "film", "şarkı", "oyun", "yemek", "içecek", "renk",
    "şehir", "ülke", "marka", "model", "tarih", "saat", "adres",
    "numara", "dosya", "klasör", "proje", "plan", "hedef",
    "kural", "süre", "konu", "sebep", "sonuç",
]

_EN_NOUNS_FOR_WH = [
    "book", "movie", "song", "game", "food", "drink", "color",
    "city", "country", "brand", "model", "date", "time", "address",
    "number", "file", "folder", "project", "plan", "goal",
    "rule", "duration", "topic", "reason", "result",
]


# Turkish question/emphatic particles. The model should not overfit to only
# ``mı/mi``: real users also write ``mu/mü``, emphatic forms, and past-tense
# variants such as ``miydi``.
_TR_SUFFIXES = [
    "mı", "mi", "mu", "mü",
    "mıdır", "midir", "mudur", "müdür",
    "mıydı", "miydi", "muydu", "müydü",
]


def _generate_tr_suffix_examples():
    """Generate balanced adjective questions for all Turkish particle forms."""
    examples = []
    for positive, negative in _TR_ADJ_PAIRS:
        for suffix in _TR_SUFFIXES:
            examples.extend([
                (f"Bu {positive} {suffix}?", 0),
                (f"Bu gerçekten {positive} {suffix}?", 0),
                (f"Bu {positive} değil {suffix}?", 1),
                (f"Bu hiç {positive} değil {suffix}?", 1),
                (f"Bu {negative} {suffix}?", 1),
            ])

    # Common noun/copula patterns extend suffix coverage beyond adjectives.
    subjects = [
        ("Sen öğrenci", 0), ("Sen robot", 0), ("Bu kitap senin", 0),
        ("Kapı açık", 0), ("Hava güzel", 0), ("Toplantı hazır", 0),
    ]
    for stem, label in subjects:
        for suffix in _TR_SUFFIXES:
            examples.append((f"{stem} {suffix}?", label))
            examples.append((f"{stem} değil {suffix}?", 1 - label))
    return examples


def _tr_particle(word: str) -> str:
    """Question particle harmonized with the last vowel of ``word``."""
    last = next((c for c in reversed(word) if c in "aeıioöuü"), "a")
    return {"a": "mı", "ı": "mı", "e": "mi", "i": "mi",
            "o": "mu", "u": "mu", "ö": "mü", "ü": "mü"}[last]


def _generate_tr_negation_examples():
    """Negation stacked with question particles.

    ``değil mi``, ``hiç ... değil mi``, ``-ebilir/-amaz`` and the emphatic
    clitics ``ya``/``ki`` each flip or hedge the expected answer, and a
    character model has to compose them morpheme by morpheme. Every
    combination is enumerated so the polarity stays consistent.
    """
    examples = []
    store = {}
    subjects = ["Hava", "Kapı", "Film", "Yemek", "Telefon", "Bilgisayar",
                "Toplantı", "Sınav"]
    positives = [pos for pos, _ in _TR_ADJ_PAIRS]
    positives += [w for w, label in _ADJ_WORDS["tr"]
                  if label == 0 and " " not in w]
    negatives = [neg for _, neg in _TR_ADJ_PAIRS]
    for subj in subjects:
        for adj in positives:
            p = _tr_particle(adj)
            _add_unique(store, examples, f"{subj} {adj} {p}?", 0)
            _add_unique(store, examples, f"{subj} {adj} {p} ya?", 0)
            _add_unique(store, examples, f"{subj} {adj} değil mi?", 1)
            _add_unique(store, examples, f"{subj} {adj} değil midir?", 1)
            _add_unique(store, examples, f"{subj} {adj} değil miydi?", 1)
            _add_unique(store, examples, f"{subj} {adj} değil mi ya?", 1)
            _add_unique(store, examples, f"{subj} {adj} değil mi ki?", 1)
            _add_unique(store, examples, f"{subj} hiç {adj} değil mi?", 1)
            _add_unique(store, examples, f"{subj} {adj} olabilir mi?", 2)
            _add_unique(store, examples, f"{subj} {adj} olmayabilir mi?", 2)
            _add_unique(store, examples, f"{subj} {adj} olamaz mı?", 1)
        for neg in negatives:
            p = _tr_particle(neg)
            _add_unique(store, examples, f"{subj} {neg} {p}?", 1)
            _add_unique(store, examples, f"{subj} {neg} değil mi?", 1)
    return examples


def _generate_en_negation_examples():
    """English negation and tag-question counterparts.

    ``..., isn't it?`` after a positive statement expects yes, while
    ``..., is it?`` after a negative statement expects no. Modal hedges
    (``could/might``) are unsure.
    """
    examples = []
    store = {}
    subjects = ["The weather", "The door", "The film", "The food",
                "The meeting", "The test", "The computer", "The water"]
    for subj in subjects:
        for pos, neg in _EN_ADJ_PAIRS:
            _add_unique(store, examples, f"Is it not {pos}?", 1)
            _add_unique(store, examples, f"Isn't it {pos}?", 1)
            _add_unique(store, examples, f"Could it not be {pos}?", 1)
            _add_unique(store, examples, f"{subj} is {pos}, isn't it?", 0)
            _add_unique(store, examples, f"{subj} is not {pos}, is it?", 1)
            _add_unique(store, examples, f"{subj} is {neg}, isn't it?", 1)
            _add_unique(store, examples, f"Could it be {pos}?", 2)
            _add_unique(store, examples, f"Might it be {pos}?", 2)
    return examples


# Present-continuous verb pairs (positive, negative). Written out explicitly
# because Turkish stem changes (kaydet->kaydediyor, onayla->onaylıyor) are not
# safe to derive mechanically.
_TR_VERB_PAIRS = [
    ("geliyor", "gelmiyor"), ("yapıyor", "yapmıyor"), ("biliyor", "bilmiyor"),
    ("anlıyor", "anlamıyor"), ("seviyor", "sevmiyor"), ("istiyor", "istemiyor"),
    ("konuşuyor", "konuşmuyor"), ("çalışıyor", "çalışmıyor"),
    ("okuyor", "okumuyor"), ("izliyor", "izlemiyor"), ("uyuyor", "uyumuyor"),
    ("yiyor", "yemiyor"), ("içiyor", "içmiyor"), ("görüyor", "görmüyor"),
    ("duyuyor", "duymuyor"), ("beğeniyor", "beğenmiyor"),
    ("katılıyor", "katılmıyor"), ("bitiriyor", "bitirmiyor"),
    ("kaydediyor", "kaydetmiyor"), ("gönderiyor", "göndermiyor"),
    ("onaylıyor", "onaylamıyor"), ("hazırlıyor", "hazırlamıyor"),
    ("buluşuyor", "buluşmuyor"), ("kazanıyor", "kazanamıyor"),
    ("kaybediyor", "kaybedemiyor"), ("öğreniyor", "öğrenemiyor"),
    ("unutuyor", "unutamıyor"), ("hatırlıyor", "hatırlamıyor"),
    ("başlıyor", "başlayamıyor"), ("bitiyor", "bitmiyor"),
]


def _tr_person_particle(verb: str, person: str) -> str:
    """Question particle + person suffix, vowel-harmonized."""
    p = _tr_particle(verb)
    table = {
        "sen": {"mı": "mısın", "mi": "misin", "mu": "musun", "mü": "müsün"},
        "biz": {"mı": "mıyız", "mi": "miyiz", "mu": "muyuz", "mü": "müyüz"},
        "siz": {"mı": "mısınız", "mi": "misiniz",
                "mu": "musunuz", "mü": "müsünüz"},
        "ben": {"mı": "mıyım", "mi": "miyim", "mu": "muyum", "mü": "müyüm"},
    }
    if person == "o":
        return p
    return table[person][p]


def _generate_verb_examples():
    """Negative/positive present-continuous questions across person frames.

    ``gelmiyor musun`` style negations are the most common real-world way
    Turkish users phrase no-questions, and each person suffix changes the
    particle, so all frames are enumerated.
    """
    examples = []
    store = {}
    frames = [
        ("Sen {v} {p}?", "sen"),
        ("O {v} {p}?", "o"),
        ("Biz {v} {p}?", "biz"),
        ("Siz {v} {p}?", "siz"),
        ("Ben {v} {p}?", "ben"),
        ("{V} {p}?", None),
    ]
    adverbs = ["", "gerçekten ", "cidden ", "hala "]
    for pos, neg in _TR_VERB_PAIRS:
        for template, person in frames:
            for verb, label in ((pos, 0), (neg, 1)):
                if person is None:
                    particle = _tr_particle(verb)
                    text = template.format(V=verb.capitalize(), p=particle)
                else:
                    particle = _tr_person_particle(verb, person)
                    text = template.format(v=verb, p=particle)
                _add_unique(store, examples, text, label)
        # Negation + adverb keeps the same label but changes the surface form.
        for adv in adverbs[1:]:
            _add_unique(store, examples,
                        f"Sen {adv}{neg} {_tr_person_particle(neg, 'sen')}?", 1)
            _add_unique(store, examples,
                        f"O {adv}{neg} {_tr_particle(neg)}?", 1)
        # "Acaba ... ?" expresses doubt -> unsure regardless of polarity.
        _add_unique(store, examples,
                    f"Acaba {neg.capitalize()} {_tr_particle(neg)}?", 2)
        _add_unique(store, examples,
                    f"Acaba sen {neg} {_tr_person_particle(neg, 'sen')}?", 2)
    return examples


# Colloquial registers: abbreviations, slang, discourse particles and
# greetings that real users type instead of the curated formal phrasing.
_TR_COLLOQUIAL = {
    0: [
        "eyw", "eyw be", "tmm", "tmm kanka", "ok", "okey", "harika", "süper",
        "mükemmel", "aynen", "aynen öyle", "doğru ya", "kesinlikle", "tabii",
        "tabii ki", "elbette", "olur ya", "tamam kanka", "anlaştık",
        "anlaştık kanka", "katılıyorum", "bence de", "bence de öyle",
        "haklısın", "doğru demişsin", "iyi fikir", "fena değil", "kötü değil",
        "idare eder", "fena sayılmaz", "olabilir", "olabilir bence",
        "bence olur", "niye olmasın", "niye olmasın ki", "neden olmasın",
        "tabii ki olur", "kesinlikle olur", "elbette olur", "memnuniyetle",
        "seve seve", "tabi", "olur canım", "tamam canım", "peki",
        "peki tamam", "hadi bakalım", "buyur", "buyur abi", "ya olur",
        "olur ya kanka", "bence güzel", "bence iyi", "bence doğru",
        "doğru olur", "mantıklı", "mantıklı bence", "fikir güzel",
        "güzel fikir", "harika fikir", "süper fikir", "ne güzel",
        "ne güzel olur", "çok iyi", "çok güzel", "çok doğru", "evet ya",
        "evet be", "evet kanka", "olur be", "tamam be", "peki ya",
        "tamam ya", "aynen kanka", "aynen abi", "doğru abi", "güzel abi",
    ],
    1: [
        "yok be", "yok ya", "yok artık", "oha yok", "imkansız", "imkansız ya",
        "asla", "asla olmaz", "olmaz ya", "olmaz be", "hayır ya", "hayır be",
        "değil ya", "değil be", "öyle değil", "öyle değil ya", "katılmıyorum",
        "katılmam", "istemiyorum", "istemem", "yapamam", "yapamam ki",
        "vazgeçtim", "vazgeç", "geçer mi", "geçmez", "fena", "berbat",
        "kötü", "çok kötü", "rezalet", "rezalet ya", "saçmalık",
        "saçmalama", "yalan", "yalan söylüyorsun", "inanmam", "inanmıyorum",
        "şüpheliyim", "kesinlikle hayır", "kesinlikle olmaz", "mümkün değil",
        "mümkün değil ki", "imkansız bence", "bence olmaz", "bence hayır",
        "olmaz bence", "yok öyle", "yok öyle bir şey", "böyle bir şey yok",
        "ne alaka", "ne alaka ya", "alaka yok", "alakası yok", "umurumda değil",
        "umursamıyorum", "önemsemiyorum", "fark etmez ama hayır",
        "fark etmez yine de hayır", "hayır kanka", "hayır abi", "yok kanka",
        "yok abi", "istemem ya", "istemiyorum ya", "olmaz kanka",
        "olmaz abi", "değil kanka", "değil abi", "asla kanka", "asla abi",
        "saçma", "saçma soru", "saçma sapan", "anlamsız", "anlamsız soru",
        "saçmalık ya", "komik mi", "şaka mı bu", "ciddi misin", "ciddi misin ya",
    ],
    2: [
        "bilmiyom", "bilmiyom ki", "bilmiyorum ya", "fikrim yok ya",
        "fikrim yok be", "valla bilmiyorum", "vallahi bilmiyorum",
        "emin değilim ya", "emin değilim be", "belki", "belki de",
        "belki öyledir", "belki değildir", "belki olur belki olmaz",
        "olabilir de olmayabilir de", "duruma göre", "duruma göre değişir",
        "değişir", "değişebilir", "belli değil", "belli değil ya",
        "henüz değil", "henüz bilmiyorum", "sonra bakarım", "sonra bakayım",
        "araştırmam lazım", "araştırayım", "kontrol edeyim", "bakayım",
        "bakmam lazım", "söylemek zor", "zor söylenir", "tahmin edemem",
        "tahmin yok", "hatırlamıyorum", "hatırlamıyorum ki", "aklımda değil",
        "aklımda yok", "kararsızım", "kararsızım ya", "iki arada",
        "iki uçta", "nötr", "tarafsızım", "farketmez", "farketmez ya",
        "her iki taraf da", "ikisi de", "ikisi de değil", "ne evet ne hayır",
        "evet de hayır da değil", "kısmen", "kısmen doğru",
        "biraz öyle biraz değil", "orta yol", "orta yol izlerim",
        "düşüneyim", "bir düşüneyim", "düşünmem lazım", "sonra söylerim",
        "şu an bilmiyorum", "şu an emin değilim", "valla emin değilim",
        "kusura bakma bilmiyorum", "afedersin bilmiyorum",
        # Greetings / small talk are not yes/no questions.
        "nbr", "nbr naber", "naber", "nabersin", "slm", "selam",
        "selam naber", "sa", "gunaydin", "günaydın", "iyi aksamlar",
        "iyi geceler", "tesekkurler", "tşk", "sağol", "eyvallah",
        "kolay gelsin", "iyi çalışmalar", "iyi tatiller", "görüşürüz",
        "hoşça kal", "güle güle", "bay bay", "kanka naber", "abi naber",
        "ya naber", "naber abi", "naber ya", "nbr kanka", "moruk naber",
        "naber moruk", "selam kanka", "selam abi", "merhaba kanka",
        "günaydın kanka", "iyi günler", "iyi günler kanka", "nasılsın",
        "nasılsın kanka", "ne haber", "ne yapıyorsun", "nereye gidiyorsun",
        "bugün ne var", "bugün program ne", "yarın ne var",
    ],
}

_EN_COLLOQUIAL = {
    0: [
        "yep", "yup", "yeah", "for sure", "for sure man", "absolutely",
        "definitely", "totally", "hell yes", "you bet", "no doubt",
        "no doubt about it", "affirmative", "roger that", "copy that",
        "say less", "say less fam", "100%", "one hundred percent",
        "for real", "fr", "bet", "bet on it", "down", "i'm down", "im down",
        "count me in", "i'm in", "im in", "lets do it", "let's go",
        "sounds good", "sounds great", "works for me", "cool", "cool cool",
        "nice", "nice one", "sweet", "awesome", "amazing", "perfect",
        "great", "good stuff", "ok cool", "ok bet", "alright", "alright bet",
        "fine by me", "go for it", "do it", "send it", "ship it", "approved",
        "confirmed", "confirmed yes", "yessir", "yep yep", "uh huh", "mm hmm",
        "indeed", "exactly", "that's right", "thats right", "you got it",
        "got it", "roger", "wilco", "aye", "yesss", "yes please",
        "sure thing", "sure thing man", "why not", "yes why not",
    ],
    1: [
        "nope", "nope nope", "nah", "nah nah", "no way", "no way jose",
        "heck no", "hell no", "absolutely not", "definitely not",
        "no thanks", "no thank you", "not really", "i don't think so",
        "i dont think so", "dont think so", "doubt it", "i doubt it",
        "hard pass", "pass", "pass on that", "im good", "i'm good",
        "i'm good thanks", "im out", "i'm out", "count me out", "not for me",
        "not my thing", "not interested", "not gonna happen",
        "fat chance", "no chance", "zero chance", "not a chance",
        "ain't happening", "aint happening", "won't happen", "wont happen",
        "never gonna happen", "negative", "deny", "denied", "rejected",
        "hard no", "maybe not", "probably not", "unlikely",
        "highly unlikely", "no way in hell", "over my dead body",
        "in your dreams", "dream on", "keep dreaming", "not even close",
        "nowhere near", "far from it", "anything but", "i'll pass",
        "ill pass", "nah i'm good", "no can do", "cant do it", "cannot do it",
        "hell nah", "absolutely not fam", "negative fam", "pass fam",
        "no shot", "no shot buddy", "out", "im out fam", "count me out fam",
    ],
    2: [
        "i dunno", "i dunno man", "idk", "idk idk", "dunno", "dunno tbh",
        "not sure", "im not sure", "i'm not sure", "unsure", "unclear",
        "uncertain", "iffy", "kinda iffy", "bit iffy", "maybe", "maybe maybe",
        "perhaps", "possibly", "probably maybe", "might be", "could be",
        "could be could not be", "might not", "could go either way",
        "it depends", "depends", "depends on the day", "depends really",
        "hard to say", "hard to tell", "tough call", "tough one",
        "coin flip", "fifty fifty", "50 50", "split decision", "on the fence",
        "still deciding", "still thinking", "thinking about it",
        "let me think", "lemme think", "need to think", "gimme a sec",
        "give me a sec", "hold on", "wait and see", "see how it goes",
        "time will tell", "we'll see", "well see", "ask me later",
        "ask me tomorrow", "not yet sure", "not decided", "undecided",
        "haven't decided", "havent decided", "cant decide", "can't decide",
        "no idea", "no clue", "beats me", "you tell me", "you decide",
        "your call", "whatever you want", "up to you", "both work",
        "either way", "both are fine", "neither really", "neither option",
        "no preference", "don't care really", "dont care really",
        "indifferent", "meh", "meh maybe", "kinda", "sorta", "sort of",
        "kind of", "somewhat", "partially", "half and half",
        "mixed feelings", "conflicted", "torn", "i'm torn", "im torn",
        "still figuring it out", "figuring it out", "research needed",
        "needs research", "no data", "no info", "unknown", "unclear tbh",
        "vague memory", "cant recall", "can't recall", "don't remember",
        "dont remember", "dont recall", "drawing a blank", "memory blank",
        "ask someone else", "google it", "look it up", "check later",
        "ill check", "i'll check", "verify first", "need to verify",
        "fact check first", "source unclear", "unsure tbh", "honestly unsure",
        "lowkey unsure", "kinda unsure", "bit unsure", "somewhat unsure",
        "not certain", "not positive", "cant confirm", "can't confirm",
        "unconfirmed", "unverified", "pending", "tbd", "to be determined",
        "waiting on info", "info pending", "no answer yet", "answer pending",
        "still open", "open question", "unresolved", "up in the air",
        "in limbo", "gray area", "borderline", "edge case",
        "depends on context", "context matters", "situational",
        "case by case", "per situation", "varies", "it varies",
        "varies a lot", "all over the place", "all over", "mixed bag",
        "hit or miss", "sometimes yes sometimes no", "yes and no",
        "yes and no at once", "both yes and no", "neither yes nor no",
        "yes no maybe",
        # Greetings / small talk.
        "hi", "hey", "hello", "yo", "sup", "what's up", "whats up",
        "how are you", "how are you doing", "how's it going",
        "hows it going", "good morning", "good evening", "good night",
        "thanks", "thank you", "thx", "ty", "cheers", "appreciate it",
        "no problem", "np", "bye", "goodbye", "see ya", "see you",
        "later", "ttyl", "g2g", "gotta go", "talk later", "catch you later",
        "lol", "lmao", "haha", "hehe", "ok cool thanks", "cool thanks",
        "nice thanks", "awesome thanks", "great thanks",
    ],
}


def _generate_colloquial_examples():
    """Slang, abbreviations and discourse particles in both languages."""
    examples = []
    store = {}
    for label in (0, 1, 2):
        for text in _TR_COLLOQUIAL[label]:
            _add_unique(store, examples, text, label)
        for text in _EN_COLLOQUIAL[label]:
            _add_unique(store, examples, text, label)
    return examples


# Common Turkish misspellings: dropped diacritics (ğ->g, ü->u, ş->s, ö->o,
# ç->c), dotless/dotted ı/i confusion, fused question particles
# ("güzelmi?"), and ALL-CAPS input. These teach the character model that
# surface noise does not change the label.
_TR_DIACRITIC_MAP = str.maketrans({"ğ": "g", "ü": "u", "ş": "s", "ö": "o", "ç": "c"})
_TR_DOTLESS_TO_DOTTED = str.maketrans({"ı": "i"})
_TR_DOTTED_TO_DOTLESS = str.maketrans({"i": "ı"})
_TR_PARTICLE_FUSION_RE = re.compile(
    r"\s+(mıydı|miydi|muydu|müydü|mısınız|misiniz|musunuz|müsünüz|"
    r"mıyım|miyim|muyum|müyüm|mısın|misin|musun|müsün|mıyız|miyiz|muyuz|müyüz|"
    r"mıdır|midir|mudur|müdür|mı|mi|mu|mü)(\?)")

_EN_TYPO_SUBS = [
    ("'", ""),           # don't -> dont, isn't -> isnt
    ("’", ""),
]


def _generate_typo_examples(rng: random.Random):
    """Deterministic typo/casing variants of the curated lists.

    Every curated Turkish/English string gets up to two surface-noise
    variants (diacritic drop, ı/i swap, fused particle, ALL-CAPS for TR,
    apostrophe drop / lowercase for EN). Labels are preserved: a typo must
    not change the answer.
    """
    examples = []
    store = {}
    tr_pool = (_TR_YES + _TR_NO + _TR_UNSURE +
               _TR_YES_EXTRA + _TR_NO_EXTRA + _TR_UNSURE_EXTRA)
    en_pool = (_EN_YES + _EN_NO + _EN_UNSURE +
               _EN_YES_EXTRA + _EN_NO_EXTRA + _EN_UNSURE_EXTRA)

    tr_labels = ([0] * len(_TR_YES) + [1] * len(_TR_NO) + [2] * len(_TR_UNSURE) +
                 [0] * len(_TR_YES_EXTRA) + [1] * len(_TR_NO_EXTRA) +
                 [2] * len(_TR_UNSURE_EXTRA))
    en_labels = ([0] * len(_EN_YES) + [1] * len(_EN_NO) + [2] * len(_EN_UNSURE) +
                 [0] * len(_EN_YES_EXTRA) + [1] * len(_EN_NO_EXTRA) +
                 [2] * len(_EN_UNSURE_EXTRA))

    def tr_variants(text: str):
        out = []
        no_diacritic = text.translate(_TR_DIACRITIC_MAP)
        if no_diacritic != text:
            out.append(no_diacritic)
        swap = (text.translate(_TR_DOTLESS_TO_DOTTED)
                if rng.random() < 0.5 else text.translate(_TR_DOTTED_TO_DOTLESS))
        if swap != text:
            out.append(swap)
        fused = _TR_PARTICLE_FUSION_RE.sub(r"\1\2", text)
        if fused != text:
            out.append(fused)
        if any(c in text for c in "çğıöşüÇĞİÖŞÜ") and text.upper() != text:
            out.append(text.upper())
        return out

    def en_variants(text: str):
        out = []
        for old, new in _EN_TYPO_SUBS:
            variant = text.replace(old, new)
            if variant != text:
                out.append(variant)
                break
        lowered = text.lower()
        if lowered != text and text.isascii():
            out.append(lowered)
        return out

    for text, label in zip(tr_pool, tr_labels):
        if len(text) > 90:
            continue
        variants = tr_variants(text)
        rng.shuffle(variants)
        for variant in variants[:2]:
            _add_unique(store, examples, variant, label)
    for text, label in zip(en_pool, en_labels):
        if len(text) > 90:
            continue
        variants = en_variants(text)
        rng.shuffle(variants)
        for variant in variants[:2]:
            _add_unique(store, examples, variant, label)
    return examples


def _tr_suffix(text: str, suffix: str) -> str:
    """Attach a Turkish question/emphatic suffix to a math statement."""
    return f"{text} {suffix}?"


def _add_unique(store: dict, examples: list, text: str, label: int) -> bool:
    """Append an example unless an equivalent (case-folded) text already exists."""
    text = _normalize_text(text)
    key = _dedup_key(text)
    if not key or key in store:
        return False
    store[key] = label
    examples.append((text, label))
    return True


def _generate_polarity_examples(rng: random.Random, target_per_class: int = 400):
    """Balance the three classes with templated examples.

    The curated lists are heavy on negations, which nudges the model to answer
    "hayır" to almost everything. This generator tops each class up to a common
    target so the model has to read the actual question instead of falling back
    to a single default label.
    """
    examples = []
    store = {}

    tr_yes_stems = ["hazırım", "uygun", "müsaitim", "katılıyorum",
                    "biliyorum", "anladım", "tamam", "hazırladım",
                    "bitirdim", "kaydettim", "gönderdim", "onayladım"]
    tr_no_stems = ["hazır değilim", "uygun değil", "müsait değilim",
                   "katılmıyorum", "bilmiyorum", "anlamadım",
                   "olmadı", "bitirmedi", "kaydetmedim",
                   "göndermedim", "reddettim", "vazgeçtim"]
    en_neg_stems = ["not ready", "not available", "unavailable", "unsure",
                   "unfinished", "unsaved", "unapproved", "sleeping"]

    tr_prefixes = ["Sen", "Bu", "O", "Biz", "Siz", "Yarın"]
    # Polarity particles. "yok mu"/"değil mi" questions are extremely common and
    # the model used to push them to unsure, so they get dedicated templates.
    tr_neg_particles = ["yok", "değil", "yoktu", "olmadı", "geçersiz",
                        "hazır değil", "kapalı", "boş", "eksik", "yanlış",
                        "bilinmiyor", "tamamlanmadı", "gönderilmedi"]
    tr_pos_particles = ["var", "doğru", "açık", "dolu", "geçerli",
                        "hazır", "tam", "aktif", "geçer", "kayıtlı"]
    # Short negated particles used as standalone questions.
    bare_neg_particles = ["yok mu", "yok mu?", "değil mi", "değil mi?",
                          "mı değil", "mi değil", "mu değil", "mü değil"]
    bare_nouns = _TR_NOUNS_FOR_WH + ["telefon", "araba", "şarj", "para",
                                     "zaman", "internet", "yetki", "kayıt"]
    unsure_phrases_tr = ["Bilmiyorum", "Emin değilim", "Fikrim yok",
                         "Araştırmam lazım", "Hatırlamıyorum",
                         "Kontrol etmeliyim", "Kararsızım", "Belli değil"]
    unsure_phrases_en = ["I don't know", "Not sure", "No idea", "Let me check",
                         "I forgot", "Needs research", "Undecided", "Unclear"]
    tr_wh = ["ne", "nerede", "nasıl", "neden", "kim", "hangisi", "kaç"]
    en_wh = ["what", "where", "how", "why", "who", "which", "how many"]

    for _ in range(target_per_class):
        stem = rng.choice(tr_yes_stems)
        _add_unique(store, examples,
                    f"{rng.choice(tr_prefixes)} {stem} {rng.choice(_TR_SUFFIXES)}?", 0)
        stem = rng.choice(tr_no_stems)
        _add_unique(store, examples,
                    f"{rng.choice(tr_prefixes)} {stem} {rng.choice(_TR_SUFFIXES)}?", 1)
        # Polarity particles over a statement ("X yok mu?" -> hayır).
        neg = rng.choice(tr_neg_particles)
        _add_unique(store, examples,
                    f"{rng.choice(tr_prefixes)} {neg} {rng.choice(_TR_SUFFIXES)}?", 1)
        pos = rng.choice(tr_pos_particles)
        _add_unique(store, examples,
                    f"{rng.choice(tr_prefixes)} {pos} {rng.choice(_TR_SUFFIXES)}?", 0)
        _add_unique(store, examples,
                    f"Bu {rng.choice(_TR_NOUNS_FOR_WH)} {rng.choice(tr_neg_particles)} {rng.choice(_TR_SUFFIXES)}?", 1)
        _add_unique(store, examples,
                    f"Are you {rng.choice(en_neg_stems)}?", 0)
        _add_unique(store, examples,
                    f"Is this {rng.choice(en_neg_stems)}?", 1)
        # Bare negated-particle questions.
        noun = rng.choice(bare_nouns)
        _add_unique(store, examples, f"{noun} {rng.choice(bare_neg_particles)}", 1)
        _add_unique(store, examples, f"Bu {noun} {rng.choice(bare_neg_particles)}", 1)
        _add_unique(store, examples,
                    f"Is the {rng.choice(_EN_NOUNS_FOR_WH)} ready?", 0)
        _add_unique(store, examples,
                    f"Is the {rng.choice(_EN_NOUNS_FOR_WH)} not ready?", 1)

        noun = rng.choice(_TR_NOUNS_FOR_WH)
        _add_unique(store, examples, f"Bu {noun} {rng.choice(tr_wh)}?", 2)
        _add_unique(store, examples, f"Bu {noun} {rng.choice(unsure_phrases_tr)}", 2)
        _add_unique(store, examples, rng.choice(unsure_phrases_tr), 2)

        noun = rng.choice(_EN_NOUNS_FOR_WH)
        _add_unique(store, examples, f"Which {noun} is it?", 2)
        _add_unique(store, examples, f"{rng.choice(en_wh)} is the {noun}?", 2)
        _add_unique(store, examples, rng.choice(unsure_phrases_en), 2)

    return examples


def _generate_math_examples(seed: int = 42, random_rounds: int = 25):
    """Generate clean, non-overlapping arithmetic yes/no examples (TR + EN).

    Keeps the dataset small enough for fast CPU training while covering all
    Turkish suffix variations so that 'mı/mi/mıdır/midir' behave identically.
    """
    rng = random.Random(seed)
    examples = []
    seen = set()

    def add(text: str, label: int):
        key = text.strip().lower()
        if key not in seen:
            seen.add(key)
            examples.append((text, label))

    # Focused set of math facts with ALL Turkish suffix variations
    # This guarantees suffix consistency without exploding the dataset.
    focus_facts = [
        (2, 3, 5, "+"), (8, 2, 6, "-"), (5, 3, 2, "-"),
        (3, 4, 12, "*"), (8, 2, 4, "/"), (10, 2, 5, "/"),
        (1, 1, 2, "+"), (5, 5, 10, "+"), (7, 2, 5, "-"),
        (2, 2, 4, "*"), (100, 10, 10, "/"),
    ]
    wrong_facts = [
        (2, 3, 6, "+"), (8, 2, 5, "-"), (5, 3, 1, "-"),
        (3, 4, 11, "*"), (8, 2, 3, "/"), (10, 2, 4, "/"),
        (1, 1, 3, "+"), (5, 5, 11, "+"), (7, 2, 4, "-"),
        (2, 2, 5, "*"), (100, 10, 9, "/"),
        # Extra emphasis on commonly confused facts
        (2, 3, 1, "-"),   # 2-3 = -1, not 1
        (2, 3, 0, "-"),   # 2-3 = -1, not 0
        (2, 3, 2, "-"),   # 2-3 = -1, not 2
        (2, 3, -2, "-"),  # 2-3 = -1, not -2
        (2, 3, 5, "*"),   # 2*3 = 6, not 5
        (2, 3, 7, "*"),   # 2*3 = 6, not 7
        (2, 3, 4, "*"),   # 2*3 = 6, not 4
    ]
    for a, b, ans, op in focus_facts:
        for suf in _TR_SUFFIXES:
            if op == "+":
                add(_tr_suffix(f"{a}+{b} = {ans}", suf), 0)
                add(_tr_suffix(f"{a}+{b} {ans}", suf), 0)
            elif op == "-":
                add(_tr_suffix(f"{a}-{b} = {ans}", suf), 0)
                add(_tr_suffix(f"{a}-{b} {ans}", suf), 0)
            elif op == "*":
                add(_tr_suffix(f"{a}*{b} = {ans}", suf), 0)
                add(_tr_suffix(f"{a}*{b} {ans}", suf), 0)
            elif op == "/":
                add(_tr_suffix(f"{a}/{b} = {ans}", suf), 0)
                add(_tr_suffix(f"{a}/{b} {ans}", suf), 0)
    for a, b, wrong, op in wrong_facts:
        for suf in _TR_SUFFIXES:
            if op == "+":
                add(_tr_suffix(f"{a}+{b} = {wrong}", suf), 1)
                add(_tr_suffix(f"{a}+{b} {wrong}", suf), 1)
            elif op == "-":
                add(_tr_suffix(f"{a}-{b} = {wrong}", suf), 1)
                add(_tr_suffix(f"{a}-{b} {wrong}", suf), 1)
            elif op == "*":
                add(_tr_suffix(f"{a}*{b} = {wrong}", suf), 1)
                add(_tr_suffix(f"{a}*{b} {wrong}", suf), 1)
            elif op == "/":
                add(_tr_suffix(f"{a}/{b} = {wrong}", suf), 1)
                add(_tr_suffix(f"{a}/{b} {wrong}", suf), 1)

    # Randomized math (bounded rounds keep the dataset from being dominated by
    # arithmetic while still covering the four operations)
    # Addition (0..15)
    for _ in range(random_rounds):
        a = rng.randint(1, 15)
        b = rng.randint(1, 15)
        ans = a + b
        wrong = ans + rng.choice([-2, -1, 1, 2])
        suf = rng.choice(_TR_SUFFIXES)
        add(_tr_suffix(f"{a}+{b} = {ans}", suf), 0)
        add(_tr_suffix(f"{a}+{b} = {wrong}", suf), 1)
        add(f"Is {a}+{b} equal to {ans}?", 0)
        add(f"Is {a}+{b} equal to {wrong}?", 1)
        add(f"{a}+{b} = {ans}?", 0)
        add(f"{a}+{b} = {wrong}?", 1)

    # Subtraction (1..20)
    for _ in range(random_rounds):
        a = rng.randint(2, 20)
        b = rng.randint(1, a)
        ans = a - b
        wrong = ans + rng.choice([-2, -1, 1, 2])
        suf = rng.choice(_TR_SUFFIXES)
        add(_tr_suffix(f"{a}-{b} = {ans}", suf), 0)
        add(_tr_suffix(f"{a}-{b} = {wrong}", suf), 1)
        add(f"Is {a}-{b} equal to {ans}?", 0)
        add(f"Is {a}-{b} equal to {wrong}?", 1)

    # Multiplication (1..10)
    for _ in range(random_rounds):
        a = rng.randint(1, 10)
        b = rng.randint(1, 10)
        ans = a * b
        wrong = ans + rng.choice([-3, -2, -1, 1, 2, 3])
        suf = rng.choice(_TR_SUFFIXES)
        add(_tr_suffix(f"{a}*{b} = {ans}", suf), 0)
        add(_tr_suffix(f"{a}*{b} = {wrong}", suf), 1)
        add(f"Is {a}*{b} equal to {ans}?", 0)
        add(f"Is {a}*{b} equal to {wrong}?", 1)

    # Division (exact integer results)
    for _ in range(random_rounds):
        b = rng.randint(2, 10)
        ans = rng.randint(1, 12)
        a = b * ans
        wrong = ans + rng.choice([-2, -1, 1, 2])
        suf = rng.choice(_TR_SUFFIXES)
        add(_tr_suffix(f"{a}/{b} = {ans}", suf), 0)
        add(_tr_suffix(f"{a}/{b} = {wrong}", suf), 1)
        add(f"Is {a}/{b} equal to {ans}?", 0)
        add(f"Is {a}/{b} equal to {wrong}?", 1)

    return examples


def _generate_template_examples():
    """Generate clean adjective & open-ended (unsure) variations."""
    examples = []

    # Turkish adjective polarity templates
    for pos, _ in _TR_ADJ_PAIRS:
        examples.append((f"Bu {pos} mi?" if pos[-1] in "ei" else
                         f"Bu {pos} mı?" if pos[-1] in "aı" else
                         f"Bu {pos} mu?" if pos[-1] in "ou" else
                         f"Bu {pos} mü?" if pos[-1] in "öü" else
                         f"Bu {pos} mı?", 0))
        examples.append((f"Bu {pos} değil mi?", 1))
        examples.append((f"Bu gerçekten {pos} mı?" if pos[-1] in "aı" else
                         f"Bu gerçekten {pos} mi?" if pos[-1] in "ei" else
                         f"Bu gerçekten {pos} mu?" if pos[-1] in "ou" else
                         f"Bu gerçekten {pos} mü?", 0))
        examples.append((f"Bu hiç {pos} değil mi?", 1))

    # English adjective polarity templates
    for pos, _ in _EN_ADJ_PAIRS:
        examples.append((f"Is this {pos}?", 0))
        examples.append((f"Is this not {pos}?", 1))
        examples.append((f"Is it really {pos}?", 0))
        examples.append((f"Isn't this {pos}?", 1))

    # Turkish open-ended WH templates -> class 2 (unsure)
    for noun in _TR_NOUNS_FOR_WH:
        examples.append((f"Hangi {noun} daha iyi?", 2))
        examples.append((f"Bu {noun} ne işe yarar?", 2))
        examples.append((f"En sevdiğin {noun} hangisi?", 2))
        examples.append((f"Bu {noun} nerede?", 2))
        examples.append((f"Yeni {noun} nasıl?", 2))
        examples.append((f"Bu {noun} ne zaman gelecek?", 2))
        examples.append((f"Bize hangi {noun} lazım?", 2))
        examples.append((f"Bu {noun} kime ait?", 2))

    # English open-ended WH templates -> class 2 (unsure)
    for noun in _EN_NOUNS_FOR_WH:
        examples.append((f"Which {noun} is better?", 2))
        examples.append((f"What is this {noun} for?", 2))
        examples.append((f"What is your favorite {noun}?", 2))
        examples.append((f"Where is the {noun}?", 2))
        examples.append((f"How is the new {noun}?", 2))
        examples.append((f"When will the {noun} arrive?", 2))
        examples.append((f"Which {noun} do we need?", 2))
        examples.append((f"Whose {noun} is this?", 2))

    return examples


def _generate_stability_expansion():
    """Add diverse, balanced TR+EN examples focusing on minority classes (0 and 2)
    and realistic conversational/technical phrasing to improve stability."""
    examples = []

    # Turkish & English conversational/technical nouns for yes/no/unsure templates
    tr_items = [
        "sunucu", "veritabanı", "bağlantı", "yedek", "güncelleme", "rapor",
        "dosya", "klasör", "ekran", "klavye", "fare", "kulaklık", "kamera",
        "mikrofon", "şifre", "hesap", "profil", "bildirim", "mesaj", "eposta",
        "sipariş", "kargo", "fatura", "ödeme", "bilet", "rezervasyon", "randevu",
        "toplantı", "sunum", "proje", "görev", "plan", "liste", "harita",
        "rota", "otobüs", "tren", "uçak", "mağaza", "kafe", "restoran",
        "eczane", "hastane", "okul", "ders", "sınav", "ödev", "kitap", "film",
        "dizi", "şarkı", "oyun", "fotoğraf", "video", "belge", "tablo", "grafik",
    ]
    en_items = [
        "server", "database", "connection", "backup", "update", "report",
        "file", "folder", "screen", "keyboard", "mouse", "headset", "camera",
        "microphone", "password", "account", "profile", "notification", "message", "email",
        "order", "delivery", "invoice", "payment", "ticket", "reservation", "appointment",
        "meeting", "presentation", "project", "task", "plan", "list", "map",
        "route", "bus", "train", "flight", "store", "cafe", "restaurant",
        "pharmacy", "hospital", "school", "class", "exam", "homework", "book", "movie",
        "series", "song", "game", "photo", "video", "document", "table", "chart",
    ]

    # Turkish: boost class 0 (yes) & class 2 (unsure) with natural templates
    for item in tr_items:
        examples.append((f"{item.capitalize()} çalışıyor mu?", 0))
        examples.append((f"{item.capitalize()} hazır mı?", 0))
        examples.append((f"Yeni {item} geldi mi?", 0))
        examples.append((f"{item.capitalize()} güncel mi?", 0))
        examples.append((f"{item.capitalize()} nerede?", 2))
        examples.append((f"{item.capitalize()} ne zaman hazır olacak?", 2))
        examples.append((f"Hangi {item} daha iyi?", 2))
        examples.append((f"{item.capitalize()} hakkında ne düşünüyorsun?", 2))
        examples.append((f"Bu {item} neden böyle?", 2))
        examples.append((f"{item.capitalize()} nasıl çalışır?", 2))
        examples.append((f"{item.capitalize()} kaç tane?", 2))
        examples.append((f"{item.capitalize()} kime ait?", 2))

    # English: boost class 0 (yes) & class 2 (unsure) with natural templates
    for item in en_items:
        examples.append((f"Is the {item} working?", 0))
        examples.append((f"Is the {item} ready?", 0))
        examples.append((f"Did the new {item} arrive?", 0))
        examples.append((f"Is the {item} up to date?", 0))
        examples.append((f"Where is the {item}?", 2))
        examples.append((f"When will the {item} be ready?", 2))
        examples.append((f"Which {item} is better?", 2))
        examples.append((f"What do you think about the {item}?", 2))
        examples.append((f"Why is this {item} like that?", 2))
        examples.append((f"How does the {item} work?", 2))
        examples.append((f"How many {item}s are there?", 2))
        examples.append((f"Whose {item} is this?", 2))

    # Speculative / ambiguous / context-dependent (class 2)
    extra_unsure = [
        ("Yarın hava nasıl olacak?", 2),
        ("Bu hafta sonu yağmur yağar mı?", 2),
        ("Bu yıl zam olur mu?", 2),
        ("Sınavda hangi konular çıkacak?", 2),
        ("Toplantı kaçta biter?", 2),
        ("Bu iş ne kadar sürer?", 2),
        ("Sence hangisini alayım?", 2),
        ("Kısmen doğru kısmen yanlış", 2),
        ("Tam olarak ne demek istedin?", 2),
        ("Duruma göre karar veririz", 2),
        ("Şu an net bir şey söyleyemem", 2),
        ("Sonra tekrar bakalım", 2),
        ("Bunu teyit etmem gerekiyor", 2),
        ("Ayrıntıları bilmiyorum", 2),
        ("Ne zaman döneceği belli değil", 2),
        ("What will the weather be like tomorrow?", 2),
        ("Will it rain this weekend?", 2),
        ("Which topics will be on the exam?", 2),
        ("What time will the meeting end?", 2),
        ("How long will this take?", 2),
        ("Which one do you think I should buy?", 2),
        ("Partly true, partly false", 2),
        ("What exactly did you mean?", 2),
        ("We'll decide depending on the situation", 2),
        ("I can't say for sure right now", 2),
        ("Let's check again later", 2),
        ("I need to verify that", 2),
        ("I don't know the details", 2),
        ("It's unclear when they'll return", 2),
    ]
    examples.extend(extra_unsure)

    # Extra clear yes confirmations (class 0)
    extra_yes = [
        ("Evet, kesinlikle katılıyorum", 0),
        ("Doğru, aynen böyle", 0),
        ("Tamam, hallederiz", 0),
        ("Olur, bana uyar", 0),
        ("Evet, kontrol ettim ve çalışıyor", 0),
        ("Evet, dosya kaydedildi", 0),
        ("Evet, ödeme onaylandı", 0),
        ("Harika, onaylıyorum", 0),
        ("Yes, I completely agree", 0),
        ("Right, that's exactly it", 0),
        ("Okay, we'll handle it", 0),
        ("Sure, that works for me", 0),
        ("Yes, I checked and it works", 0),
        ("Yes, the file is saved", 0),
        ("Yes, the payment is confirmed", 0),
        ("Great, approved", 0),
    ]
    examples.extend(extra_yes)

    return examples


def _generate_conversation_balance_examples():
    """Add diverse TR+EN yes (0) and unsure (2) examples covering daily topics,
    current/web-worthy questions, and follow-up style phrasings to improve
    class balance and real-world accuracy."""
    examples = []

    tr_topics = [
        ("kahve", "sıcak"), ("çay", "hazır"), ("yemek", "taze"), ("su", "soğuk"),
        ("oda", "aydınlık"), ("ofis", "sakin"), ("yol", "açık"), ("trafik", "rahat"),
        ("film", "sürükleyici"), ("kitap", "faydalı"), ("şarkı", "güzel"), ("oyun", "eğlenceli"),
        ("hava", "güneşli"), ("deney", "başarılı"), ("kod", "temiz"), ("site", "hızlı"),
        ("uygulama", "stabil"), ("sistem", "aktif"), ("ağ", "güvenli"), ("şarj", "yeterli"),
        ("ses", "net"), ("görüntü", "keskin"), ("renk", "uyumlu"), ("beden", "uygun"),
        ("fiyat", "makul"), ("indirim", "geçerli"), ("garanti", "devam ediyor"),
        ("kargo", "ulaştı"), ("ders", "verimli"), ("sınav", "kolay"),
        ("tatil", "keyifli"), ("otel", "temiz"), ("bilet", "onaylı"),
        ("rezervasyon", "aktif"), ("randevu", "kesin"), ("proje", "tamam"),
        ("rapor", "doğru"), ("yedek", "güncel"), ("sürüm", "kararlı"),
        ("çözüm", "etkili"),
    ]
    for noun, adj in tr_topics:
        particle = "mi" if adj[-1] in "ei" else ("mı" if adj[-1] in "aı" else ("mu" if adj[-1] in "ou" else "mü"))
        examples.append((f"{noun.capitalize()} {adj} {particle}?", 0))
        examples.append((f"Bugün {noun} {adj} {particle}?", 0))
        examples.append((f"{noun.capitalize()} gerçekten {adj} {particle}?", 0))
        examples.append((f"Yeni {noun} nasıl?", 2))
        examples.append((f"{noun.capitalize()} neden böyle?", 2))
        examples.append((f"En iyi {noun} hangisi?", 2))
        examples.append((f"{noun.capitalize()} ne kadar?", 2))
        examples.append((f"{noun.capitalize()} ne zaman değişir?", 2))

    en_topics = [
        ("coffee", "hot"), ("tea", "ready"), ("food", "fresh"), ("water", "cold"),
        ("room", "bright"), ("office", "quiet"), ("road", "open"), ("traffic", "light"),
        ("movie", "engaging"), ("book", "useful"), ("song", "nice"), ("game", "fun"),
        ("weather", "sunny"), ("test", "passing"), ("code", "clean"), ("site", "fast"),
        ("app", "stable"), ("system", "active"), ("network", "secure"), ("battery", "enough"),
        ("audio", "clear"), ("image", "sharp"), ("color", "matching"), ("size", "right"),
        ("price", "fair"), ("discount", "valid"), ("warranty", "active"),
        ("package", "delivered"), ("lesson", "helpful"), ("exam", "easy"),
        ("vacation", "relaxing"), ("hotel", "clean"), ("ticket", "confirmed"),
        ("booking", "active"), ("appointment", "confirmed"), ("project", "done"),
        ("report", "accurate"), ("backup", "current"), ("release", "stable"),
        ("solution", "effective"),
    ]
    for noun, adj in en_topics:
        examples.append((f"Is the {noun} {adj}?", 0))
        examples.append((f"Is the {noun} really {adj}?", 0))
        examples.append((f"Is today's {noun} {adj}?", 0))
        examples.append((f"How is the new {noun}?", 2))
        examples.append((f"Why is the {noun} like this?", 2))
        examples.append((f"Which {noun} is best?", 2))
        examples.append((f"How much is the {noun}?", 2))
        examples.append((f"When does the {noun} change?", 2))

    # Current-info / web-worthy questions -> always class 2 (triggers web research)
    web_unsure = [
        ("Güncel dolar kuru ne?", 2),
        ("Euro bugün kaç TL?", 2),
        ("Bugün altın fiyatı ne kadar?", 2),
        ("İstanbul'da şu an hava durumu nasıl?", 2),
        ("Ankara'da yarın yağmur var mı?", 2),
        ("Türkiye'nin güncel nüfusu kaç?", 2),
        ("Son dakika haberlerinde ne var?", 2),
        ("Bugün maç saat kaçta?", 2),
        ("Süper Lig puan durumu ne?", 2),
        ("Borsa bugün nasıl açıldı?", 2),
        ("Güncel benzin fiyatı ne kadar?", 2),
        ("En son Python sürümü hangisi?", 2),
        ("En son Android sürümü nedir?", 2),
        ("Bu yıl asgari ücret ne kadar?", 2),
        ("Bugün resmi tatil mi?", 2),
        ("What is the current USD to TRY rate?", 2),
        ("What is the gold price today?", 2),
        ("What is the weather in Istanbul right now?", 2),
        ("What is the current population of Turkey?", 2),
        ("What are the latest news headlines?", 2),
        ("What time is the match today?", 2),
        ("What is the latest Python version?", 2),
        ("What is the latest iOS version?", 2),
        ("What is the current Bitcoin price?", 2),
        ("Who won the game last night?", 2),
        ("Who is the current CEO of OpenAI?", 2),
        ("When is the next solar eclipse?", 2),
        ("What happened in the stock market today?", 2),
    ]
    examples.extend(web_unsure)

    return examples


def _build_datasets(seed: int = 42):
    """Assemble deduplicated, conflict-free examples and split them stratified
    into TRAIN / VALIDATION / CALIBRATION / TEST."""
    raw = []
    for t in _TR_YES:
        raw.append((t, 0))
    for t in _TR_NO:
        raw.append((t, 1))
    for t in _TR_UNSURE:
        raw.append((t, 2))
    for t in _EN_YES:
        raw.append((t, 0))
    for t in _EN_NO:
        raw.append((t, 1))
    for t in _EN_UNSURE:
        raw.append((t, 2))

    raw.extend(_generate_template_examples())
    raw.extend(_generate_tr_suffix_examples())
    raw.extend(_generate_tr_negation_examples())
    raw.extend(_generate_en_negation_examples())
    raw.extend(_generate_verb_examples())
    raw.extend(_generate_colloquial_examples())
    raw.extend(_generate_typo_examples(rng=random.Random(seed + 7)))
    raw.extend(_generate_polarity_examples(rng=random.Random(seed),
                                           target_per_class=200))
    raw.extend(_generate_math_examples(seed=seed, random_rounds=25))
    raw.extend(_generate_fact_examples())
    raw.extend(_generate_stability_expansion())
    raw.extend(_generate_conversation_balance_examples())

    # Extra curated blocks (see section 3 header) keep the short-answer,
    # statement-style and technical phrasings in the training mix.
    for t in _TR_YES_EXTRA:
        raw.append((t, 0))
    for t in _TR_NO_EXTRA:
        raw.append((t, 1))
    for t in _TR_UNSURE_EXTRA:
        raw.append((t, 2))
    for t in _EN_YES_EXTRA:
        raw.append((t, 0))
    for t in _EN_NO_EXTRA:
        raw.append((t, 1))
    for t in _EN_UNSURE_EXTRA:
        raw.append((t, 2))
    for t in _EN_NO_NEG:
        raw.append((t, 1))
    for t in _EN_ADJ_NEG:
        raw.append((t, 1))
    for text, label in _EXTRA_QA:
        raw.append((text, label))
    for text, label in _EXTRA_HARD:
        raw.append((text, label))

    # Adjective polarity in both languages: the label depends on whether the
    # adjective is positive or negative, not on the sentence shape.
    for word, label in _ADJ_WORDS["tr"]:
        raw.append((f"Sen {word} mısın?", label))
        raw.append((f"Sen {word} değil misin?", 1 - label))
        raw.append((f"Bu {word} mi?", label))
    for word, label in _ADJ_WORDS["en"]:
        raw.append((f"Are you {word}?", label))
        raw.append((f"Is this {word}?", label))

    # Deduplicate (case-insensitive) and drop any conflicting labels
    by_text = {}
    conflicts = set()
    for text, label in raw:
        clean = _normalize_text(text)
        key = _dedup_key(clean)
        if not key:
            continue
        if key in by_text and by_text[key][1] != label:
            conflicts.add(key)
        elif key not in by_text:
            by_text[key] = (clean, label)

    for key in conflicts:
        del by_text[key]

    # Group by class for the stratified train / validation / calibration /
    # test split. Validation drives early stopping and model selection,
    # calibration fits the temperature and confidence threshold, and the test
    # set is held out: it is never used for training or tuning.
    by_class = {0: [], 1: [], 2: []}
    for item in by_text.values():
        by_class[item[1]].append(item)

    rng = random.Random(seed)
    train_data = []
    validation_data = []
    calibration_data = []
    test_data = []

    for cls in (0, 1, 2):
        items = list(by_class[cls])
        rng.shuffle(items)
        n = len(items)
        # Roughly 70/10/10/10 per class, with a floor so every split keeps
        # enough examples of each class.
        n_test = max(50, n // 10)
        n_calibration = max(50, n // 10)
        n_validation = max(50, n // 10)
        test_data.extend(items[:n_test])
        calibration_data.extend(items[n_test:n_test + n_calibration])
        validation_data.extend(items[n_test + n_calibration:n_test + n_calibration + n_validation])
        train_data.extend(items[n_test + n_calibration + n_validation:])

    # The no-class ends up roughly twice as large as the others because the
    # curated lists are negation-heavy. A cap experiment (dropping the surplus)
    # made every evaluation set worse, so the surplus stays: the weighted loss
    # already compensates for the imbalance without discarding signal.

    # Apply only to the training side. This keeps validation, calibration and
    # test examples unseen while teaching the character model common user
    # input variations.
    heldout_keys = {
        _dedup_key(text)
        for text, _ in validation_data + calibration_data + test_data
    }
    augmented = list(train_data)
    for text, label in train_data:
        variants = []
        if text.endswith("?"):
            variants.append(text[:-1])
        elif text and text[-1].isalnum():
            variants.append(text + "?")
        variants.append(re.sub(r"\s+", " ", text))
        for variant in variants:
            variant = _normalize_text(variant)
            key = _dedup_key(variant)
            if key and key not in heldout_keys and key != _dedup_key(text):
                augmented.append((variant, label))

    # Keep augmentation bounded and deterministic so retraining is reproducible.
    rng.shuffle(augmented)
    train_data = augmented
    rng.shuffle(validation_data)
    rng.shuffle(calibration_data)
    rng.shuffle(test_data)
    return train_data, validation_data, calibration_data, test_data


def _normalize_text(text: str) -> str:
    """Normalize harmless formatting differences without changing meaning."""
    return normalize_text(text)


def _dedup_key(text: str) -> str:
    # casefold handles English case and Turkish Unicode more consistently than
    # lower(); punctuation is retained because it can carry question intent.
    return _normalize_text(text).casefold()


TRAIN_DATA, VALIDATION_DATA, CALIBRATION_DATA, TEST_DATA = _build_datasets(
    seed=42)


if __name__ == "__main__":
    from collections import Counter

    splits = {
        "train": TRAIN_DATA,
        "validation": VALIDATION_DATA,
        "calibration": CALIBRATION_DATA,
        "test": TEST_DATA,
    }
    for name, data in splits.items():
        c = Counter(label for _, label in data)
        print(f"{name.capitalize():12s} examples: {len(data):5d} "
              f"distribution: {dict(sorted(c.items()))}")
    keys = {name: {t.lower() for t, _ in data} for name, data in splits.items()}
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = keys[names[i]] & keys[names[j]]
            print(f"Overlap {names[i]}/{names[j]}: {len(overlap)}")
    print(f"Label names: {LABEL_NAMES}")
