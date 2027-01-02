import time,torch;t0=time.time()
import talk
t=talk.Talk(); print('load',time.time()-t0)
def ask(*lines):
    t.web=None; t.new()
    out=[]
    for l in lines:
        n=len(t.trees); got=t.hear(l)
        if l.endswith('?'):
            a=t.reply(); out.append((a,t.last['tag'])); t.trees.pop()
    return out
def raw(*trees_lines):   # everything kept, incl. earlier questions
    t.web=None; t.new()
    for l in trees_lines: t.hear(l)
    a=t.reply(); return a,t.last['tag'],t.last.get('went')
if __name__=='__main__':
    for L in [("Bob is happy.","Is Bob sad?"),("Bob is happy.","Is Bob happy?"),("Bob is sad.","Is Bob happy?"),("Bob is happy.","Is Bob angry?"),("Bob is happy.","Is Bob tall?"),
      ("Bob is happy.","Is Bob glad?"),("The soup is hot.","Is the soup cold?"),("The door is open.","Is the door closed?"),("The dog is big.","Is the dog small?"),("Bob is not happy.","Is Bob sad?"),
      ("Bob has a car. Bob needs gas.","Does Bob have gas?"),("Bob has a car. Bob needs gas.","Does he have gas?"),
      ("I love cats.","Who loves cats?"),("I love cats.","What do I love?"),("I love cats.","Do I love cats?"),("I love cats.","Do you love cats?"),("You love cats.","Do I love cats?"),("He loves cats.","Who loves cats?"),("Anna loves dogs. I love cats.","Who loves cats?"),("I have a dog.","Who has a dog?"),("I have a dog.","What do you have?"),("You have a dog.","What do you have?"),("You are kind.","Who is kind?")]:
        a=time.time(); print(L, ask(*L), round(time.time()-a,1),flush=True)
    print('--- earlier question left in')
    for L in [("Is Bob sad?","Is Bob sad?"),("Is Bob sad? Is Bob sad?",),("Does Anna have a dog?","Does Anna have a dog?"),("Does Anna have a dog?","What does Anna have?"),("Is the soup hot?","What is the soup like?")]:
        print(L,'REPL:',ask(*L),'RAW:',raw(*L),flush=True)
