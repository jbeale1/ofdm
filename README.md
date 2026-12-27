Testing with Tx from NiceRF SA818S VHF module at 146.55 MHz, and Rx being Yaesu FTM-150R / Digirig I obtained this result:

Create WAV file to play through Audacity into mic input of SA818S module (nominal amplitude 0.87 mVrms):
```
>python ofdm_ldpc.py tx --load ofdm_snr.json --rate 5/6 --margin -1 --bytes 50000
19 carriers of 64-QAM, 16 carriers of 256-QAM, rate 5/6
20167 bit/s raw, 16806 bit/s after FEC, 16364 bit/s for the payload
50000 bytes in 253 blocks, 26.0 s
```

Analyze recorded WAV file from Yaesu receiver:
```
>python ofdm_ldpc.py rx rx_20261226_210813.wav
Sync at 5.799 s, correlation 0.99
SNR by frequency:
     0- 500 Hz   23.5 dB
   500-1000 Hz   25.7 dB
  1000-1500 Hz   26.1 dB
  1500-2000 Hz   26.8 dB
  2000-2500 Hz   26.1 dB
  2500-3000 Hz   25.0 dB
  3000-3500 Hz   24.4 dB
  3500-4000 Hz   22.0 dB
Timing drift over frame: 16 us
Errors before FEC: 0.42 %
Errors after FEC:  0 bits (0.00e+00)
LDPC iterations:   3
Blocks with good CRC: 253 of 253
```

| Setting | Payload rate | Errors before FEC | Decoder iterations |
|---|---|---|---|
| Uniform 256-QAM 5/6 | 18.9 kbit/s | 1.64% | 7 |
| Loaded 5/6 | 16.4 kbit/s | 0.42% | 3 |
