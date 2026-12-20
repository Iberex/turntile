# Femto-demo: houten Tetris-blokjes herkennen

Een Orbbec Femto Bolt herkent houten Tetris-blokjes op tafel: welk blokje het is
en hoe het ligt. Alleen met diepte en infrarood, zonder kleurenbeeld.
De gebruiker schrijft Nederlands: antwoord in het Nederlands, kort en eenvoudig.
Code en commentaar zijn in het Engels.

## Twee computers

| | Demo-pc | Desktop |
|---|---|---|
| Waarvoor | De volledige demo, ook de herkenning | De code schrijven met Claude |
| Camera | Ja | Nee |
| Kracht | Zwak: Celeron N5095, 4 kernen, 8 GB | Sterk |
| Git | Haalt alleen op | Past aan en pusht |

- Pas code alleen aan op de desktop. Wijzigingen op de demo-pc blokkeren het bijwerken.
- `live_demo.py` op de demo-pc kijkt elke 15 seconden op GitHub en herstart de demo bij
  een nieuwe versie. Werk op de branch `feature/week1-testing-femto-basic-blocks`, niet op `main`.
  Een push naar die branch staat dus meteen op de demo-pc.
  Push alleen code die werkt, en alleen als de gebruiker dat wil.
- De herkenning moet snel genoeg zijn op de demo-pc. Een meting op de desktop zegt
  daar niets over: laat de gebruiker de snelheid op de demo-pc aflezen.
- Zet geen achtergrondscripts op de demo-pc die blijven draaien: de processor zit snel vol.

## Eerst te doen: veel nauwkeuriger en veel sneller

Dit is wat de gebruiker nu het belangrijkst vindt. Meet eerst, pas dan aan, en meet opnieuw.

**Meten**
- Gebruik de opgenomen beelden in `testbeelden` (als die map er is) met het juiste
  antwoord erbij. Tel: juiste vorm, juiste houding, fout in mm en graden, tijd per beeld.
- Zijn er te weinig beelden, vraag de gebruiker dan om er op de demo-pc op te nemen.
- Controleer bij elke versnelling dat de nauwkeurigheid niet daalt.

**Waarom het traag aanvoelt** (gezien op 20-12-2026 in `web_demo.py`)
- Herkennen duurde in één meting minstens 4 seconden, met 3 blokjes en alleen I en O aan.
  Er draaiden toen ook andere programma's.
- De camera en de herkenning zitten in dezelfde lus: tijdens het rekenen staat het beeld stil.
- Het sensorbeeld ververst bewust traag: elke 0,4 s gemaakt, en de pagina haalt het maar
  elke derde keer op. Dat is ongeveer 1,5 beelden per seconde.
- Pas na 4 stille beelden (ongeveer 0,3 s) begint het rekenen.

**Ideeën voor snelheid, nog niet getest**
1. Laat blokjes die niet bewogen staan en zoek alleen opnieuw waar het beeld veranderde.
2. Zet de herkenning los van de camera, en hou een kern vrij zodat het beeld vloeiend blijft.
3. Toon snel een eerste antwoord en verfijn daarna.
4. Ververs het sensorbeeld vaker, met een kleiner beeld.

**Ideeën voor nauwkeurigheid, nog niet getest**
1. Gebruik het gemiddelde van enkele stille beelden in plaats van één beeld: minder ruis.
2. Laat de gebruiker de echte maten van de blokjes nameten (`UNIT_MM`, `THICK_MM`).
3. Zet de blokjes verder dan 20 cm van de lens en de camera hoger: dichterbij is er geen
   diepte en blijft alleen de omtrek over.
4. Wissel pas van antwoord als het nieuwe duidelijk beter past, tegen heen en weer springen.

## Bestanden

- `web_demo.py` + `page.html`: de demo, een webpagina die de blokjes in 3D toont
- `recognize.py`: herkenning van alle 7 vormen, door mogelijke houdingen na te rekenen en
  met het beeld te vergelijken
- `demo.py`: camera uitlezen en lens- en tafelberekeningen, gebruikt door `web_demo.py`.
  Is ook nog de oude demo met een gewoon venster, die alleen O en I kent
- `live_demo.py` / `start_demo_live.bat`: demo met automatisch bijwerken
- `start_demo.bat`: demo zonder bijwerken, voor de dag van de demo zelf
- `background.npz`: kalibratie van de tafel, hoort bij de demo-pc en staat niet in Git
## Opstelling

- De camera kan nog niet recht boven de tafel hangen. Hij staat laag en kijkt schuin.
- Dichter dan ongeveer 20 cm raakt de sensor overbelicht en geeft hij geen diepte.
- Maten van de blokjes staan bovenaan in `recognize.py`.

## Nieuwe computer klaarzetten

Python 3.12 en Git zijn nodig. De map `venv` staat niet in Git, dus maak die opnieuw:

```powershell
py -3.12 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Afspraken over de code

- Eenvoudige, leesbare code zonder extra lagen. Instellingen staan bovenaan het bestand.
- Zonder camera kun je de demo niet volledig testen. Zeg dat eerlijk, en zeg wat de
  gebruiker op de demo-pc moet controleren.
