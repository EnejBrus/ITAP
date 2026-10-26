# 2.1: Izbira nastavitev samo na VALIDACIJSKI množici
import time


def _nauci_zaporedni_model(model, lr, n_epoh, seme):
    """Skupna učna zanka za naš RNN in vgrajena modela iz 2.3 (CPU)."""
    # Lokalni generator določa vrstni red učnih primerov. Pri ponovitvi
    # z istim semenom dobimo iste nabore in lahko ponovimo izbrani poskus.
    generator = torch.Generator().manual_seed(seme)
    nalagalnik = DataLoader(
        TensorDataset(Xt_train, yt_train), batch_size=32,
        shuffle=True, generator=generator, num_workers=0
    )
    optimizator = torch.optim.Adam(model.parameters(), lr=lr)
    zgodovina = []

    # Pri tako majhnih matrikah usklajevanje več CPU niti pogosto stane
    # več kot sam račun. Prejšnjo nastavitev po učenju vedno obnovimo.
    prejsnje_niti = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for epoha in range(n_epoh):
            model.train()
            for x_nabor, y_nabor in nalagalnik:
                optimizator.zero_grad()             # odstranimo stare gradiente
                napoved = model(x_nabor)             # napoved naslednje vrednosti
                izguba = F.mse_loss(napoved, y_nabor)
                izguba.backward()                   # gradienti skozi vseh 20 korakov
                optimizator.step()                  # Adam posodobi uteži

            # Validacijske primere le ovrednotimo; na njih NE učimo uteži.
            model.eval()
            with torch.no_grad():
                ocena = r2(ys_val, model(Xt_val).numpy())
            zgodovina.append(float(ocena))
    finally:
        torch.set_num_threads(prejsnje_niti)

    # To so uteži ZADNJE epohe. Spodaj najboljšo epoho izberemo iz
    # zgodovine in nato model ponovno naučimo točno toliko epoh.
    return model, zgodovina


def nauci_rnn(n_skritih=32, lr=1e-2, n_epoh=60, seme=0):
    """Vrne naučen RNN in seznam validacijskih R² po vsaki epohi."""
    if not 1 <= n_epoh <= 60:
        raise ValueError("Število epoh mora biti med 1 in 60.")
    torch.manual_seed(seme)                          # ponovljive začetne uteži
    model = RNNMreza(n_skritih=n_skritih)
    return _nauci_zaporedni_model(model, lr, n_epoh, seme)


# Tenzorji so na CPU; ta del ne potrebuje podatkov ali modelov iz naloge 1.
Xt_train, yt_train = torch.from_numpy(Xs_train), torch.from_numpy(ys_train)
Xt_val, yt_val = torch.from_numpy(Xs_val), torch.from_numpy(ys_val)
seme_izbire = 0
rezultati_izbire, zgodovine_izbire = [], {}

print(f"{'Skriti':>6} {'lr':>8} {'Izbrana epoha':>15} {'Najboljši val. R²':>19}")
for n_skritih in (8, 32, 64):
    for lr in (1e-3, 1e-2):
        _, zgodovina = nauci_rnn(n_skritih, lr, 60, seme_izbire)
        # Indeksi se začnejo z 0, epohe pa z 1: zato prištejemo 1.
        najboljsa_epoha = int(np.argmax(zgodovina)) + 1
        najboljsi_r2 = zgodovina[najboljsa_epoha - 1]
        rezultati_izbire.append({
            "n_skritih": n_skritih, "lr": lr,
            "n_epoh": najboljsa_epoha, "r2_val": najboljsi_r2
        })
        zgodovine_izbire[(n_skritih, lr)] = zgodovina
        print(f"{n_skritih:6d} {lr:8.3g} {najboljsa_epoha:15d} {najboljsi_r2:19.4f}",
              flush=True)

# Izberemo konfiguracijo z največjim validacijskim R² (test je še nedotaknjen).
izbrane_nastavitve = max(rezultati_izbire, key=lambda rezultat: rezultat['r2_val'])
print("\nIzbrane nastavitve:", izbrane_nastavitve, flush=True)

fig, ax = plt.subplots(figsize=(10, 4))
for (n_skritih, lr), zgodovina in zgodovine_izbire.items():
    ax.plot(range(1, 61), zgodovina, label=f"h={n_skritih}, lr={lr:g}", alpha=0.8)
ax.set(xlabel="epoha", ylabel="R² (validacijska)",
       title="Izbira skritih nevronov, stopnje učenja in števila epoh")
ax.legend(ncol=2)
ax.grid(alpha=0.2)
plt.tight_layout()
plt.show()

# Ponovno začnemo z začetnimi utežmi in učimo samo izbrano število epoh.
# Enako seme ponovi izbrani poskus; testnih podatkov ne dodajamo učenju.
model_rnn_izbran, zgodovina_rnn_izbran = nauci_rnn(
    izbrane_nastavitve['n_skritih'], izbrane_nastavitve['lr'],
    izbrane_nastavitve['n_epoh'], seme_izbire
)
assert np.isclose(zgodovina_rnn_izbran[-1], izbrane_nastavitve['r2_val'])

# Šele zdaj ENKRAT napovemo testne cilje izbranega RNN.
model_rnn_izbran.eval()
with torch.no_grad():
    napoved_test_rnn = model_rnn_izbran(torch.from_numpy(Xs_test)).numpy()
rezultati_test = {
    "Zadnja vrednost": float(r2(ys_test, Xs_test[:, -1])),
    "Linearni model": float(r2(ys_test, napovej_linearno(Xs_test, beta))),
    "Izbrani RNN": float(r2(ys_test, napoved_test_rnn))
}
print("\nKončna primerjava na testni množici (R²):")
for ime, ocena in rezultati_test.items():
    print(f"{ime:<20}: {ocena:.4f}")
print("Najboljši testni rezultat:", max(rezultati_test, key=rezultati_test.get))
# Večji R² je boljši: 1 pomeni popolno napoved, 0 napoved s povprečjem.
# Rezultatov testa ne uporabljamo za nadaljnjo izbiro nastavitev.
