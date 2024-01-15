Berikut adalah daftar errata dan perbaikan serta penjelasan lanjut pada buku "**Kecerdasan Buatan dengan Deep Learning**".

Jika Anda menemukan kesalahan tulis dll. pada buku, mohon menghubungi penulis via _learnedmachines@gmail.com_

## BAB 1
#### Halaman 4
:memo: Tertulis pada kotak proses ke-3 Gambar 1.1 : "_Penggunaan Model_" :arrow_right: seharusnya: "_Pendistribusian Model_"

## BAB 6

#### Halaman 57
:memo: Catatan kaki no. 15 tertulis: "_(False **Negatif**) akan bertambah._" :arrow_right: seharusnya: "_(False **Positif**) akan bertambah._"

#### Halaman 61
:memo: Paragraf ke-1 tertulis: "_...dengan menggunakan library **Panda**_" :arrow_right: seharusnya: "_...dengan menggunakan library **Pandas**_"

:memo: Paragraf ke-2 tertulis: "_...disediakan oleh **dari** library Pandas._" :arrow_right: seharusnya: "_...disediakan oleh library Pandas_."

#### Halaman 64
:memo: Paragraf ke-4 tertulis: "_Berikut tiga fungsi dari **Sklean**..._" :arrow_right: seharusnya: "_Berikut tiga fungsi dari **Sklearn**..._"

## BAB 7

#### Halaman 84
:memo: Rumus **MAE** tepat di bawah Paragraf ke-3 tidak diperlukan.

## BAB 8

#### Halaman 114
:memo: Paragraf ke-2 tertulis: "_...pada **Gambar 4.5**_" :arrow_right: seharusnya: "_...pada **Gambar 4.6**_."

## BAB 9

#### Halaman 125
:memo: Eq. 40 baris ke-2 tertulis: "_z = (0 x 0,2)..._" :arrow_right: seharusnya: "_z = (0 x 0)_..."

#### Halaman 130 
:memo: Baris ke-2 pada matriks penghitungan fungsi sigmoid tertulis: $`e^{0,2}`$, $`e^{0,4}`$, $`e^{1,3}`$ :arrow_right: seharusnya: $`e^{-0,2}`$, $`e^{-0,4}`$, $`e^{-1,3}`$ (revisi 15-Jan-2024)

:memo: Baris ke-5 pada matriks penghitungan fungsi sigmoid tertulis: $`e^{-0,4}`$, $`e^{0,2}`$ :arrow_right: seharusnya: $`e^{0,4}`$, $`e^{-0,2}`$ (revisi 15-Jan-2024)

#### Halaman 148
:memo: Catatan kaki nomor 25, ditambahkan kalimat: _"Pada Gambar 9.14 nilai piksel telah dinormalisasi menjadi nilai diantara 0 dan 1."_

#### Halaman 150
:memo: Kalimat pertama pada paragraf terakhir tertulis: "_...akan **terlilhat**..._" :arrow_right: seharusnya: "_...dengan menggunakan library **Pandas**_"

## BAB 10

#### Halaman 158
:memo: Semua kata **epochs** yang tertulis pada Paragraf ke-3, ke-4 dan ke-5 :arrow_right: seharusnya: **iterasi**

#### Halaman 162
:memo: Semua kata **epochs** yang tertulis pada Paragraf ke-4 :arrow_right: seharusnya: **iterasi**

#### Halaman 163
:memo: Semua kata **epochs** yang tertulis pada Paragraf ke-2 dan ke-5 :arrow_right: seharusnya: **iterasi**

#### Halaman 170
:memo: Pada Gambar 10.9 terdapat kesalahan nama kolom Berat (norm) yang seharusnya Gaji (norm). Kemudian terdapat perbaikan hitungan nilai normalisasi pada tinggi :arrow_right: gambar yang telah direvisi [bisa diunduh disini](https://github.com/smirzap/AI-dengan-DL/blob/164205fd07bf6afca7117d61a6b08a84f0baef33/gambar/Gambar%2010_9%20revisi.jpg).

#### Halaman 171
:memo: Pada nomor 3 dalam penghitungan nilai normalisasi, hasil penghitungan tertulis: **-1,7** :arrow_right: seharusnya: **-1,6**

#### Halaman 173
:memo: Paragraf ke-1. Tertulis vektor _**a**_, _**g'**_ dan _**g**_ :arrow_right: seharusnya: _**a<sub>4</sub>**_, _**g<sub>4</sub>'**_, dan _**g<sub>4</sub>**_

:memo: Paragraf ke-1 di akhir kalimat "...menggunakan Eq. 73 dan Eq. 74." **terdapat catatan kaki** berikut: 

"_Vektor variabel input **x<sup>(i)</sup>** merupakan vektor dari nilai-nilai fungsi aktivasi **pada suatu neuron** terhadap masing-masing example dalam Mini-Batch, sedangkan nilai rata-rata dan deviasi standar dihitung dari nilai-nilai fungsi aktivasi tersebut. Contoh ini memperlihatkan batchnorm untuk neuron a<sub>4</sub>. Untuk penghitungan neuron-neuron yang lain dapat dilihat pada [file Excel berikut](https://github.com/smirzap/AI-dengan-DL/raw/b9f9b44db4d634dcca011296d4af6dd327bc141e/data/penghitungan_batchnorm.xlsx)._"

:memo: Pada Gambar 10.11 terdapat kesalahan hitung nilai normalisasi :arrow_right: gambar yang telah direvisi [bisa diunduh disini.](https://github.com/smirzap/AI-dengan-DL/blob/164205fd07bf6afca7117d61a6b08a84f0baef33/gambar/Gambar%2010_11%20revisi.jpg)

## BAB 11

#### Halaman 221

:memo: Paragraf ke-5 tertulis: "_...DNN dengan **1** Hidden Layer..._" :arrow_right: seharusnya: "_...DNN dengan **2** Hidden Layer..._"

:memo: Pada kode program baris ke-3 LeNet-5 tertulis: `input_shape=(32, 32, 1) `:arrow_right: seharusnya: `input_shape=(28, 28, 1) `
**Catatan**: pada kode program di Google Colab, telah dilakukan padding pada gambar MNIST sehingga ukuran gambar menjadi `(32, 32)` sehingga `input_shape `ditulis sebagai `(32, 32, 1)` sesuai dengan arsitektur LeNet-5.

#### Halaman 225

:memo: Pada kode program baris ke-2 LeNet-5 tertulis: `input_shape=(32, 32, 1) `:arrow_right: seharusnya: `input_shape=(28, 28, 1) `

## BAB 12

#### Halaman 245 
:memo: Baris kode program no-1 tertulis: `from tensorflow.keras.model` :arrow_right: seharusnya: `from tensorflow.keras.models`

#### Halaman 254
:memo: Baris kode program no-5 tertulis: `from tensorflow.keras.model` :arrow_right: seharusnya: `from tensorflow.keras.models`
