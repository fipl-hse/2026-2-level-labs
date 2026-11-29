from main import TextProcessor 

tp = TextProcessor('_')


r1 = tp._tokenize("She is happy. He is happy.")
e1 = ('s','h','e','_','i','s','_','h','a','p','p','y','_',
      'h','e','_','i','s','_','h','a','p','p','y','_')
print("Пример 1:", r1 == e1)
print("  получили:", r1)

r2 = tp._tokenize("She is happy. He is happy")
e2 = ('s','h','e','_','i','s','_','h','a','p','p','y','_',
      'h','e','_','i','s','_','h','a','p','p','y')
print("Пример 2:", r2 == e2)
print("  получили:", r2)


cases = [
    "abc123def",
    "Hello, world!",
    "   ",
    "",
    "123 456",
    "a  b",
]
for c in cases:
    print(repr(c), '->', tp._tokenize(c))


enc = tp.encode("She is happy. He is happy.")
print("encode:", enc)
print("ожидали: (1, 2, 3, 0, 4, 1, 0, 2, 5, 6, 6, 7, 0, 2, 3, 0, 4, 1, 0, 2, 5, 6, 6, 7, 0)")

dec = tp.decode(enc)
print("decode:", dec)
print("ожидали: She is happy he is happy..")
