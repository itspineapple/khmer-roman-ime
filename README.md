# Khmer Romanized IME

> *You already type Khmer in English letters. Surely, your computer ought to understand.*

![Typing romanized Khmer in LibreOffice Writer and getting Khmer script](docs/demo.gif)

If you've ever chatted in Khmer, chances are you've typed something like `tos nham bay` rather than reach for a Khmer keyboard.

It is a familiar habit, born of convenience and carried from one conversation to the next. And yet, for all the words we've written this way, desktop computers have remained rather deaf to them.

So I began working on something to bring the two a little closer.

Khmer Romanized IME lets you write Khmer with Latin letters, then turns those letters into Khmer script through a little language model running on your own machine.

Think Pinyin, perhaps, though Khmer romanization has no single rulebook. We have made our own conventions, each of us spelling things as we learned them.

```text
you type:    nham bay nv?
you get:     ញ៉ាំបាយនៅ?
```

The lovely thing is that you needn't change the way you write.

`knhom`, `nh`, `khnhom`. Each has its own history, its own little place in the way we speak online. Some habits have been with us since 2014, perhaps longer. The model was trained on real-world Romanized Khmer, so you may keep the spellings you've grown accustomed to.

It understands a little code-switching, too:

```text
ot mean wifi te

អត់មាន wifi ទេ
```

English words may remain English. Not every word needs a new beginning.

And the old chat conventions have not been forgotten:

```text
kmeng2 → ក្មេងៗ
```

The number `2` has found its calling beyond arithmetic. Who are we to deny it?

## Using it

The input method works in phrases. As you type a sentence, or merely a part of one, the model offers possible Khmer conversions along the way.

The original Latin text is always kept as the final candidate. Should none of the suggestions suit you, your own words remain yours to keep.

| Key | While typing a phrase | Otherwise |
|---|---|---|
| Letters | Add to the phrase | Start a phrase |
| `0`–`9` | Add to the phrase (`2` → ៗ) | Normal digit |
| Space | Continue the phrase | Normal space |
| Enter | Commit highlighted candidate | Normal Enter |
| ↓ / Tab | Next candidate | Normal |
| ↑ / Shift+Tab | Previous candidate | Normal |
| Click | Commit selected candidate | – |
| Backspace | Remove a character | Normal |
| Esc | Cancel the phrase | Normal |
| `. , ? !` and friends | Commit top candidate, then type punctuation | Normal |

Spaces do not immediately commit the current conversion. You may write a longer phrase before choosing the words that best express what you meant.

The aim is not to teach you a new way to write, but to let the computer learn a little of yours.

## A little about privacy

The model is approximately 7 MiB and runs locally through ONNX Runtime. No cloud inference requests or external services are involved in converting your text.

An input method is entrusted with nearly everything you type: messages left unsent, passwords, passing thoughts, and the occasional typo best left unseen. That is a great deal of trust to ask for the sake of turning a few letters into words.

So the conversion stays on your machine. No network connection is needed for inference.

Some things are better kept close.

## Where it runs

| Platform | Status |
|---|---|
| Linux (Fcitx5) | **Alpha**. Builds and passes tests; real-world typing is being tested. |
| Linux (IBus) | Planned |
| Windows | Planned |
| macOS | Planned |

For now, the project calls Fcitx5 home. It works with desktop environments such as KDE Plasma, Hyprland, and Sway.

IBus support is planned for GNOME and other environments that use it. Windows and macOS may follow when the shared conversion engine is ready to meet their respective input method frameworks.

I began with Linux simply because it is where I spend my days. Every little thing must begin somewhere.

## Getting started

### Arch Linux

For Arch and its derivatives, the package may be built and installed directly:

```bash
git clone https://github.com/itspineapple/khmer-roman-ime
cd khmer-roman-ime/linux/arch
makepkg -si
```

This pulls in `fcitx5` and `onnxruntime` as dependencies.

After installation:

1. Open KDE System Settings → Keyboard → Virtual Keyboard.
2. Select **Fcitx 5**.
3. Log out and back in.
4. Open System Settings → Input Method.
5. Add **Khmer (Romanized)**. You may need to uncheck "Only show current language".
6. Keep **Keyboard - English (US)** above it in the input method list.

For other desktop environments, make sure Fcitx5 starts with your session. The [Fcitx5 setup guide](https://fcitx-im.org/wiki/Setup_Fcitx_5) covers the remaining configuration.

Use **Ctrl+Space** to switch between English and Khmer.

And should you still keep the familiar Khmer NiDA layout, you may add **Keyboard - Khmer** as another input method. There is no need to bid farewell to an old friend.

One small Wayland annoyance: Chrome, Brave, VS Code, and Discord may need the `--enable-wayland-ime` launch flag to work properly with input methods.

### Building from source

The project uses C++20 and CMake. You'll need:

- A C++20 compiler
- CMake
- Fcitx5 development headers
- ONNX Runtime

Build and run the tests:

```bash
cmake -B build -DCMAKE_INSTALL_PREFIX=/usr
cmake --build build
ctest --test-dir build
```

Install:

```bash
sudo cmake --install build
```

If your distribution does not package ONNX Runtime, you may use Microsoft's prebuilt release and provide its locations:

```bash
-DORT_INCLUDE_DIR=<ort>/include \
-DORT_LIBRARY=<ort>/lib/libonnxruntime.so
```

You may also build only the command-line converter, without the Fcitx5 frontend:

```bash
-DENABLE_FCITX5=OFF
```

The CLI lets you experiment with the model and inspect its conversions without the desktop input method.

```console
$ khmer-roman sok sabay te
សុខសប្បាយទេ
សោកសប្បាយទេ
...
sok sabay te
```

## How it's built

The project is divided between a shared C++ engine and the frontends that bring it to each platform.

```text
core/          Shared C++ engine
               ONNX inference, beam search, phrase splitting

linux/fcitx5/  Fcitx5 frontend
               Key events, preedit, candidate window

linux/arch/    Arch Linux packaging
               PKGBUILD

model/         Samdei Type Mini v4.0
               Original model, LICENSE and NOTICE

tests/         Reference outputs from the Python implementation
               Golden tests for the C++ decoder

tools/         Scripts for regenerating reference outputs
```

The heart of the conversion lives in `core/`. The Fcitx5 frontend receives the keystrokes and presents the candidates; the shared engine does the work of inference and decoding.

The decoder is a C++ port of Samdei's original Python implementation. Keeping it apart from the frontend means other platforms may one day share the same engine, rather than each learning the same lessons anew.

That is the hope, at least. The road ahead will doubtless have its own surprises.

### Testing the decoder

Porting an inference pipeline between languages seems a simple enough undertaking, until tokens are handled differently or candidates appear in a different order.

To keep the port honest, I generated reference outputs using Samdei's original Python implementation (`onnx_infer.py`). They live in `tests/golden.json`.

The C++ decoder is tested against these outputs and must produce identical candidates in identical order. The cases include mixed English, `kmeng2`, capital letters, and other inputs.

The tests pass, giving me confidence that the port behaves consistently with the original implementation.

This proves that the decoder agrees with its reference. It does not prove that every word it chooses is right. That, alas, is another matter.

### Performance

A short phrase takes approximately 3–6 ms to convert on a laptop CPU.

The model is small enough to run locally, without a dedicated GPU or remote inference service.

Speed has not troubled me much. It is choosing the right words that keeps things interesting.

## Things worth knowing

This is still an alpha project, and it has a few rough edges:

- **Sometimes it gets confused.** Every now and then, a candidate appears that you never invited. Even keyboards have their peculiar moments.
- **Borrowed words and technical terms can be hit or miss.** Especially uncommon ones that seldom find their way into everyday conversation.
- **Long sentences are split into chunks of 8 words.** Beyond that, the model begins repeating itself, so conversion happens in smaller pieces.
- **The original input is preserved.** Should none of the candidates be right, your Latin text is still there.
- **Only Fcitx5 is implemented so far.** IBus, Windows, and macOS remain on the road ahead.

It cannot know every spelling a person might invent, nor can it always guess the word they had in mind. Some things will still need a little guidance from the candidate list.

There is much left to learn, and real-world use will show where the next improvements ought to be made.

## Credits

A few excellent projects, a little C++, and enough duct tape to hold the whole affair together. This work owes much to those who came before it.

- **[Samdei Type Mini](https://huggingface.co/samdei/samdei-type-mini)** by **Mengsay Loem and Samdei Labs**.

  The language model that turns Romanized Khmer into Khmer script. Used unmodified, with its original LICENSE and NOTICE. The C++ decoder is a port of their Python reference implementation.

  [Original implementation](https://github.com/Samdei-Labs/samdei-type) · Apache-2.0.

- **[Fcitx5](https://github.com/fcitx/fcitx5)** by the Fcitx contributors.

  The Linux input method framework responsible for keyboard integration, preedit, and candidate presentation. A great deal of difficult work, already done.

- **[ONNX Runtime](https://github.com/microsoft/onnxruntime)** by Microsoft.

  Runs the model locally. MIT.

- **[nlohmann/json](https://github.com/nlohmann/json)** by Niels Lohmann.

  Used for reading the model vocabulary. MIT.

Full attribution, licenses, and citations are available in [CREDITS.md](CREDITS.md).

## A note on the project

It started with a simple wish: to make typing Khmer on my desktop feel as effortless as speaking it in everyday conversation.

AI coding agents lent their hand in building much of this project. There are still a few questionable decisions hiding in the code, but that's part of the process. I wasn't trying to build something perfect. I had an idea, and I wanted to see if I could make it work.

There is still a long road ahead, and many things yet to mend. But for now, it works. I can sit at my desk, type the way that feels natural, and see my words become the language they were meant to be.

I made this because I wished it were here. And if it should find its way to you, and make your days a little easier, then my hours were not spent in vain.

Should you find a bug, discover an interesting romanization, or encounter a conversion that makes little sense, you are welcome to open an issue. Every way of writing has a story to tell, and yours may help this little project grow.

## License

[Apache-2.0](LICENSE).

The project uses the same license as the model and the original implementation from which the decoder was ported.
