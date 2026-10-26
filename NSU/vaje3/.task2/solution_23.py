# 2.3 (dodatno): Vgrajena nn.RNN in nn.GRU
class VgrajenaRNNMreza(nn.Module):
    def __init__(self, n_skritih, vrsta='RNN'):
        super().__init__()
        if vrsta == 'RNN':
            celica = nn.RNN
        elif vrsta == 'GRU':
            celica = nn.GRU
        else:
            raise ValueError("Vrsta mora biti RNN ali GRU.")
        # batch_first=True določa vrstni red (B, T, značilke).
        # Imamo eno značilko na korak in eno rekurenčno plast.
        self.rekurenca = celica(1, n_skritih, batch_first=True)
        self.izhod = nn.Linear(n_skritih, 1)

    def forward(self, x):
        # (B, T) -> (B, T, 1); začetno stanje je privzeto ničelno.
        _, h_zadnje = self.rekurenca(x.unsqueeze(-1))
        # h_zadnje: (št. plasti, B, h). Zadnja plast vrne (B, h).
        return self.izhod(h_zadnje[-1]).squeeze(1)


# Primerjamo pri ISTEM številu skritih nevronov, lr, številu epoh, semenu
# in vrstnem redu naborov. Vsi modeli tečejo na CPU z eno nitjo.
# To je primerjava pri fiksnih nastavitvah, ne ločeno iskanje najboljšega GRU.
primerjava_vgrajenih = []
zgodovine_vgrajenih = {}
for ime in ('Naša celica', 'nn.RNN', 'nn.GRU'):
    torch.manual_seed(seme_izbire)
    h = izbrane_nastavitve['n_skritih']
    model = (RNNMreza(h) if ime == 'Naša celica'
             else VgrajenaRNNMreza(h, vrsta=ime.split('.')[1]))

    zacetek = time.perf_counter()
    model, zgodovina = _nauci_zaporedni_model(
        model, izbrane_nastavitve['lr'],
        izbrane_nastavitve['n_epoh'], seme_izbire
    )
    trajanje = time.perf_counter() - zacetek
    # Čas vključuje učenje in validacijo po vsaki epohi pri vseh modelih.
    primerjava_vgrajenih.append((
        ime, sum(p.numel() for p in model.parameters()),
        zgodovina[-1], max(zgodovina), trajanje
    ))
    zgodovine_vgrajenih[ime] = zgodovina
    print(f"{ime}: končni val. R² = {zgodovina[-1]:.4f}, čas = {trajanje:.1f} s",
          flush=True)

print(f"\n{'Model':<15} {'Parametri':>10} {'Končni val. R²':>16} "
      f"{'Največji val. R²':>18} {'Čas [s]':>10}")
for ime, parametri, koncni, najboljsi, trajanje in primerjava_vgrajenih:
    print(f"{ime:<15} {parametri:10d} {koncni:16.4f} {najboljsi:18.4f} {trajanje:10.1f}")

fig, ax = plt.subplots(figsize=(9, 4))
for ime, zgodovina in zgodovine_vgrajenih.items():
    ax.plot(range(1, len(zgodovina) + 1), zgodovina, label=ime)
ax.set(xlabel='epoha', ylabel='R² (validacijska)',
       title='Primerjava celic pri enakih nastavitvah učenja')
ax.grid(alpha=0.2)
ax.legend()
plt.tight_layout()
plt.show()

# nn.RNN s tanh računa isto vrsto rekurence kot naša celica, vendar ima
# ločeni matriki za vhod in skrito stanje ter dva vektorja odmikov.
# Zato začetne uteži in rezultati niso identični niti pri istem semenu.
# GRU ima vrata za nadzor ohranjanja in posodabljanja spomina: to lahko
# olajša učenje odvisnosti, a poveča število parametrov in računanja.
# Vgrajene plasti lahko pospešijo račun, ker zanko izvajajo v optimizirani
# implementaciji. Dejanski čas in kakovost preverimo v zgornji tabeli;
# GRU ni nujno hitrejši ali boljši pri teh fiksnih nastavitvah.
# Testne množice v tej dodatni primerjavi ne uporabljamo.
