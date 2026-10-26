# 2.2: Avtoregresivna napoved 20 korakov naprej
# Novo seme ustvari 500 NOVIH zaporedij, ne prepiše pa rng iz priprave podatkov.
Z_vec_korakov = zaporedja(500, 40, np.random.default_rng(12345))
prave_prihodnje = Z_vec_korakov[:, 20:]


def napovej_vec_korakov(zacetna_okna, model, n_korakov=20):
    """model: 'rnn' ali 'linearni'; vrne matriko (št. zaporedij, št. korakov)."""
    # Kopija prepreči spremembe izvirnih podatkov. Vsak model ima svoje okno.
    okna = zacetna_okna.copy()
    napovedi = np.empty((len(okna), n_korakov), dtype=np.float32)
    model_rnn_izbran.eval()
    with torch.no_grad():
        for korak in range(n_korakov):
            if model == 'rnn':
                naslednja = model_rnn_izbran(torch.from_numpy(okna)).numpy()
            elif model == 'linearni':
                naslednja = napovej_linearno(okna, beta)
            else:
                raise ValueError("Model mora biti 'rnn' ali 'linearni'.")
            napovedi[:, korak] = naslednja

            # Odstranimo najstarejšo vrednost in dodamo LASTNO napoved.
            # Pravih prihodnjih vrednosti med napovedovanjem ne razkrivamo.
            okna = np.concatenate(
                [okna[:, 1:], naslednja[:, None]], axis=1
            ).astype(np.float32)
    return napovedi


napovedi_vec_rnn = napovej_vec_korakov(Z_vec_korakov[:, :20], 'rnn')
napovedi_vec_linearni = napovej_vec_korakov(Z_vec_korakov[:, :20], 'linearni')

# Za vsak horizont računamo R² čez vseh 500 zaporedij, ne čez čas enega
# zaporedja. Tako vsak stolpec primerja isto oddaljeno prihodnost.
r2_vec_rnn = np.array([
    r2(prave_prihodnje[:, k], napovedi_vec_rnn[:, k]) for k in range(20)
])
r2_vec_linearni = np.array([
    r2(prave_prihodnje[:, k], napovedi_vec_linearni[:, k]) for k in range(20)
])
koraki = np.arange(1, 21)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(koraki, r2_vec_rnn, 'o-', label='Izbrani RNN')
ax.plot(koraki, r2_vec_linearni, 's--', label='Linearni model')
ax.axhline(0, color='gray', lw=1, ls=':')
ax.set(xlabel='Korak napovedi', ylabel='R² čez 500 novih zaporedij',
       title='Napovedi postopoma nadomeščajo prave vrednosti v vhodnem oknu',
       xticks=koraki)
ax.grid(alpha=0.2)
ax.legend()
# R² je lahko tudi negativen, zato osi ne omejimo na interval [0, 1].
plt.tight_layout()
plt.show()

print(f"{'Korak':>6} {'RNN R²':>12} {'Linearni R²':>14}")
for k in (0, 4, 9, 19):
    print(f"{k + 1:6d} {r2_vec_rnn[k]:12.4f} {r2_vec_linearni[k]:14.4f}")
print("\nZakaj se napaka praviloma povečuje?")
print("Vsaka napoved postane vhod naslednje napovedi, zato se napake prenašajo")
print("in kopičijo. Model je bil učen na pravih, šumnih oknih, pozneje pa vidi")
print("vedno več svojih napovedi. Majhna napaka v periodi ali fazi s časom")
print("povzroči večji zamik. Naključnega šuma prihodnjih vrednosti tudi ni mogoče")
print("napovedati. Zaradi periodičnosti R² ne pada nujno na vsakem koraku.")
