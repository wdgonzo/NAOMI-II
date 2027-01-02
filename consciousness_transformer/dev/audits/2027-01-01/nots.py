import talk as K
t=K.Talk(remembers=False)
for told,q in ((["Bob is not sad."],"Is Bob sad?"),(["Bob is not short."],"Is Bob short?"),(["Bob is not tall."],"Is Bob tall?"),
 (["Happy is not sad.","Bob is happy."],"Is Bob sad?"),(["Happy people are not sad.","Bob is happy."],"Is Bob sad?"),(["Nobody who is happy is sad.","Bob is happy."],"Is Bob sad?"),(["If someone is happy, they are not sad.","Bob is happy."],"Is Bob sad?"),(["Sad is the opposite of happy.","Bob is happy."],"Is Bob sad?"),
 (["Tall people are not short.","Bob is tall."],"Is Bob short?"),(["If someone is tall, they are not short.","Bob is tall."],"Is Bob short?"),(["Short is the opposite of tall.","Bob is tall."],"Is Bob short?"),
 (["Young people are not old.","Ann is young."],"Is Ann old?"),(["If someone is young, they are not old.","Ann is young."],"Is Ann old?"),(["Old is the opposite of young.","Ann is young."],"Is Ann old?"),
 (["If someone is tall, they are strong.","Bob is tall."],"Is Bob strong?")):
    t.new(); [t.hear(x) for x in told]; t.hear(q); print("NOT"," ".join(told),"|",q,"->",t.reply(),flush=True)
